# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Real Newton GPU checks of VBD checkpoints on cables, cloth and soft bodies."""

from types import SimpleNamespace

import h5py
import newton
import numpy as np
import pytest
import torch
import warp as wp
from isaaclab_newton.assets import CableObject
from isaaclab_newton.checkpoints import VBDCheckpoint, checkpoint_adapter
from isaaclab_newton.physics import NewtonCfg, VBDSolverCfg
from isaaclab_newton.recorders import NewtonCheckpointRecorder
from isaaclab_newton.sim.spawners.materials import (
    NewtonDeformableBodyMaterialCfg,
    NewtonSurfaceDeformableBodyMaterialCfg,
)
from isaaclab_newton.simrewind import NewtonRewindBackend
from newton.solvers import SolverVBD

import isaaclab.cloner as cloner
import isaaclab.sim as sim_utils
from isaaclab.assets import AssetBaseCfg, CableObjectCfg, DeformableObject, DeformableObjectCfg
from isaaclab.managers import RecorderManager, RecorderManagerBaseCfg, RecorderTermCfg
from isaaclab.sim import GroundPlaneCfg, SimulationCfg, UsdPhysicsCollisionCfg, build_simulation_context
from isaaclab.sim.spawners.materials import CableMaterialCfg
from isaaclab.sim.spawners.shapes import CableCfg
from isaaclab.simrewind import SimRewind
from isaaclab.test.utils import DeviceScope, test_devices
from isaaclab.utils import configclass

DT = 1.0 / 600.0
pytestmark = [pytest.mark.integration, pytest.mark.parametrize("device", test_devices(DeviceScope.CUDA))]


class _Scene:
    """A cable pinned at one end swings under a falling cloth and both land on the ground.

    Optionally, a two-link pendulum with a driven, limited revolute joint swings beside them.
    """

    def __init__(
        self, device, *, cable=True, cloth=True, hinge=False, worlds=1, cloth_mass=0.01, extra_box=None, **solver_kwargs
    ):
        base = newton.ModelBuilder()
        base.default_shape_cfg.ke = 1.0e5
        base.default_shape_cfg.mu = 0.5
        if extra_box is not None:
            # A static box added first, so that it shifts the index of every later shape.
            base.add_shape_box(-1, hx=0.05, hy=0.05, hz=0.05, cfg=extra_box)
        if hinge:
            upper = base.add_link(xform=wp.transform((0.0, 1.0, 1.0), wp.quat_identity()), mass=1.0)
            base.add_shape_box(upper, hx=0.2, hy=0.05, hz=0.05)
            lower = base.add_link(xform=wp.transform((0.4, 1.0, 1.0), wp.quat_identity()), mass=1.0)
            base.add_shape_box(lower, hx=0.2, hy=0.05, hz=0.05)
            left, right = (
                wp.transform((-0.2, 0.0, 0.0), wp.quat_identity()),
                wp.transform((0.2, 0.0, 0.0), wp.quat_identity()),
            )
            shoulder = base.add_joint_revolute(
                -1,
                upper,
                parent_xform=wp.transform((-0.2, 1.0, 1.0), wp.quat_identity()),
                child_xform=left,
                axis=(0.0, 1.0, 0.0),
                target_ke=50.0,
                target_kd=1.0,
                target_pos=0.3,
                limit_lower=-0.5,
                limit_upper=0.5,
                limit_ke=1.0e4,
            )
            elbow = base.add_joint_revolute(
                upper,
                lower,
                parent_xform=right,
                child_xform=left,
                axis=(0.0, 1.0, 0.0),
                limit_lower=-0.2,
                limit_upper=0.2,
                limit_ke=1.0e4,
            )
            base.add_articulation([shoulder, elbow])
        if cable:
            points = [wp.vec3(-0.6 + 0.1 * i, 0.0, 0.8) for i in range(13)]
            bodies, _ = base.add_rod(
                rod=newton.Rod(points, radius=0.02),
                stretch_stiffness=1.0e6,
                bend_stiffness=5.0,
                twist_stiffness=5.0,
                bend_damping=0.05,
                twist_damping=0.05,
            )
            pin = bodies[0]
            base.body_mass[pin] = 0.0
            base.body_inv_mass[pin] = 0.0
            base.body_inertia[pin] = wp.mat33(0.0)
            base.body_inv_inertia[pin] = wp.mat33(0.0)
        if cloth:
            base.add_cloth_grid(
                pos=wp.vec3(-0.3, -0.3, 1.1),
                rot=wp.quat_identity(),
                vel=wp.vec3(0.0),
                dim_x=12,
                dim_y=12,
                cell_x=0.05,
                cell_y=0.05,
                mass=cloth_mass,
                tri_ke=1.0e4,
                tri_ka=1.0e4,
                tri_kd=1.0e-4,
                edge_ke=1.0e-2,
                particle_radius=0.01,
            )
        base.add_ground_plane()
        if worlds > 1:
            builder = newton.ModelBuilder()
            builder.replicate(base, copy_count=worlds, spacing=(0.0, 0.0, 0.0), separate_worlds=True)
        else:
            builder = base
        builder.color()
        self.model = builder.finalize(device=device)
        self.pipeline = newton.CollisionPipeline(self.model)
        self.contacts = self.pipeline.contacts()
        solver_kwargs.setdefault("deterministic", wp.DeterministicMode.RUN_TO_RUN)
        self.solver = SolverVBD(self.model, iterations=8, **solver_kwargs)
        self.state, self.dst, self.control = self.model.state(), self.model.state(), self.model.control()

    def step(self, count=1):
        for _ in range(count):
            self.state.clear_forces()
            self.pipeline.collide(self.state, self.contacts)
            self.solver.step(self.state, self.dst, self.control, self.contacts, DT)
            self.state.assign(self.dst)

    def frames(self, adapter, count):
        out = []
        for _ in range(count):
            self.step()
            with wp.ScopedDevice(adapter.device):
                out.append({k: v.numpy().copy() for k, v in adapter.capture(self.state, self.control).items()})
        return out


@configclass
class _CheckpointCfg(RecorderManagerBaseCfg):
    newton = RecorderTermCfg(class_type=NewtonCheckpointRecorder)


def _compare(actual, expected):
    for tick, (got, ref) in enumerate(zip(actual, expected, strict=True)):
        assert got.keys() == ref.keys()
        for name, value in got.items():
            assert value.tobytes() == ref[name].tobytes(), (tick, name)


def test_cable_and_cloth_resume_exactly(device):
    """Restoring a contact-rich cable and cloth reproduces every following step bit for bit."""
    scene = _Scene(device)
    adapter = checkpoint_adapter(scene.solver)
    assert isinstance(adapter, VBDCheckpoint)
    rewind = SimRewind(NewtonRewindBackend(adapter, scene.state, scene.control), require_repeatable=True)
    assert rewind.capabilities.engine == "newton.vbd" and not rewind.capabilities.fanout
    scene.step(300)  # the cloth lies on the ground and the swinging cable
    assert scene.contacts.soft_contact_count.numpy()[0] > 0 and scene.contacts.rigid_contact_count.numpy()[0] > 0
    saved = rewind.capture(300)
    assert {"vbd.body_q_prev", "vbd.joint_lambda_lin", "state.particle_q"} <= saved._payload.keys()
    pointers = scene.state.particle_q.ptr, scene.solver.body_q_prev.ptr
    reference = scene.frames(adapter, 60)
    scene.step(30)  # move past the replayed window before rewinding
    assert rewind.restore(saved, expected_tick=300) == 300
    _compare(scene.frames(adapter, 60), reference)
    assert pointers == (scene.state.particle_q.ptr, scene.solver.body_q_prev.ptr)


@pytest.mark.parametrize("field", ["body_q_prev", "joint_lambda_lin", "joint_lambda_ang", "joint_drive_lambda"])
def test_resume_needs_solver_state(device, field):
    """Leaving one carried-over solver array stale changes the replay, so the checkpoint must hold it."""
    scene = _Scene(device, hinge=True)
    adapter = VBDCheckpoint(scene.solver)
    scene.step(40)  # the cable and pendulum are still swinging, so their multipliers change every step
    saved = adapter.capture(scene.state, scene.control)
    reference = scene.frames(adapter, 30)
    stale = wp.clone(getattr(scene.solver, field))
    adapter.restore(scene.state, scene.control, saved)
    wp.copy(getattr(scene.solver, field), stale)
    replay = scene.frames(adapter, 30)
    assert any(not np.array_equal(got[k], ref[k]) for got, ref in zip(replay, reference) for k in ref)


def test_particles_need_no_solver_state(device):
    """Cloth alone resumes from its State and Control, and the checkpoint holds no solver arrays."""
    scene = _Scene(device, cable=False)
    adapter = VBDCheckpoint(scene.solver)
    scene.step(300)
    assert scene.contacts.soft_contact_count.numpy()[0] > 0
    saved = adapter.capture(scene.state, scene.control)
    assert not any(name.startswith("vbd.") for name in saved)
    reference = scene.frames(adapter, 30)
    adapter.restore(scene.state, scene.control, saved)
    _compare(scene.frames(adapter, 30), reference)


def test_invalid_checkpoints_are_rejected_before_writing(device):
    """A checkpoint from another model or with non-finite values leaves the live state untouched."""
    scene = _Scene(device)
    adapter = VBDCheckpoint(scene.solver)
    scene.step(10)
    saved = adapter.capture(scene.state, scene.control)
    other = _Scene(device, cloth_mass=0.02)
    other_adapter = VBDCheckpoint(other.solver)
    before = other.state.particle_q.numpy().copy()
    with pytest.raises(ValueError, match="Incompatible checkpoint model"):
        other_adapter.restore(other.state, other.control, saved)
    assert np.array_equal(other.state.particle_q.numpy(), before)
    poisoned = {k: wp.clone(v) for k, v in saved.items()}
    poisoned["vbd.joint_lambda_lin"].fill_(wp.vec3(float("nan")))
    scene.step(5)
    live = scene.state.particle_q.numpy().copy(), scene.solver.joint_lambda_lin.numpy().copy()
    with pytest.raises(ValueError, match="Non-finite checkpoint field"):
        adapter.restore(scene.state, scene.control, poisoned)
    assert np.array_equal(scene.state.particle_q.numpy(), live[0])
    assert np.array_equal(scene.solver.joint_lambda_lin.numpy(), live[1])
    del poisoned["vbd.joint_lambda_lin"]
    with pytest.raises(ValueError, match="Incompatible checkpoint fields"):
        adapter.restore(scene.state, scene.control, poisoned)


def test_visual_only_shapes_do_not_change_checkpoint_compatibility(device):
    """A checkpoint restores into a scene that also loaded a visual shape, but not into one with another collider."""
    scene = _Scene(device)
    scene.step(10)
    saved = VBDCheckpoint(scene.solver).capture(scene.state, scene.control)
    expected = {name: value.numpy().tobytes() for name, value in saved.items()}

    visual = newton.ModelBuilder.ShapeConfig(has_shape_collision=False, has_particle_collision=False)
    drawn = _Scene(device, extra_box=visual)
    assert drawn.model.shape_count == scene.model.shape_count + 1
    adapter = VBDCheckpoint(drawn.solver)
    adapter.restore(drawn.state, drawn.control, saved)
    restored = adapter.capture(drawn.state, drawn.control)
    assert {name: value.numpy().tobytes() for name, value in restored.items()} == expected

    obstacle = _Scene(device, extra_box=newton.ModelBuilder.ShapeConfig())
    with pytest.raises(ValueError, match="Incompatible checkpoint model"):
        VBDCheckpoint(obstacle.solver).restore(obstacle.state, obstacle.control, saved)


def test_hinge_resumes_exactly(device):
    """A driven, limited revolute pendulum resumes bit for bit alongside the cable and cloth."""
    scene = _Scene(device, hinge=True)
    adapter = VBDCheckpoint(scene.solver)
    scene.step(300)
    assert np.abs(scene.solver.joint_drive_lambda.numpy()).max() > 0
    saved = adapter.capture(scene.state, scene.control)
    reference = scene.frames(adapter, 30)
    adapter.restore(scene.state, scene.control, saved)
    _compare(scene.frames(adapter, 30), reference)


def test_mass_changes_invalidate_earlier_checkpoints_only(device):
    """Pinning a particle stales checkpoints taken before it, while later ones still restore."""
    scene = _Scene(device, cable=False)
    adapter = VBDCheckpoint(scene.solver)
    scene.step(10)
    before = adapter.capture(scene.state, scene.control)
    inv_mass = scene.model.particle_inv_mass.numpy()
    inv_mass[0] = 0.0
    scene.model.particle_inv_mass.assign(inv_mass)
    scene.solver.notify_model_changed(newton.ModelFlags.PARTICLE_PROPERTIES)
    scene.step(10)
    after = adapter.capture(scene.state, scene.control)
    with pytest.raises(ValueError, match="Incompatible checkpoint model"):
        adapter.restore(scene.state, scene.control, before)
    adapter.restore(scene.state, scene.control, after)


def test_unsupported_configurations_are_rejected(device):
    """Configurations whose carried-over state the adapter does not cover fail at construction."""
    with pytest.raises(NotImplementedError, match="rigid contact history"):
        VBDCheckpoint(_Scene(device, cloth=False, rigid_contact_history=True).solver)
    with pytest.raises(NotImplementedError, match="integrated by another solver"):
        VBDCheckpoint(_Scene(device, cloth=False, integrate_with_external_rigid_solver=True).solver)
    scene = _Scene(device, worlds=2)
    with pytest.raises(ValueError, match="does not support world fan-out"):
        NewtonRewindBackend(VBDCheckpoint(scene.solver), scene.state, scene.control, replicated_worlds=True)
    assert not VBDCheckpoint(_Scene(device, deterministic=wp.DeterministicMode.NOT_GUARANTEED).solver).repeatable


def test_recorder_round_trip(device, tmp_path):
    """The checkpoint recorder stores VBD rows in HDF5, and a restored row replays the recorded steps."""
    scene = _Scene(device)
    backend = SimpleNamespace(solver=scene.solver, state_0=scene.state, control=scene.control, actuators=None)
    env = SimpleNamespace(
        num_envs=1,
        device=device,
        sim=SimpleNamespace(
            is_playing=lambda: True,
            backend_manager=SimpleNamespace(backend=backend, notify_state_restored=lambda: None),
        ),
        cfg=SimpleNamespace(
            decimation=1, sim=SimpleNamespace(dt=DT, render_interval=1), scene=SimpleNamespace(num_envs=1)
        ),
    )
    manager = RecorderManager(_CheckpointCfg(dataset_export_dir_path=str(tmp_path)), env)
    term = manager.get_term("newton")
    try:
        manager.record_post_reset([0])
        for _ in range(320):
            scene.step()
            manager.record_post_physics_decimation_step()
        manager.export_episodes([0])
    finally:
        manager.close()
    with h5py.File(tmp_path / "dataset.hdf5") as dataset:
        episode = dataset["data/demo_0"]
        assert len(episode["newton/state.particle_q"]) == 321
        assert episode["newton/vbd.rigid_pose_rebaseline_mask"].dtype == np.bool_
        term.restore(episode, 300)
        adapter = checkpoint_adapter(scene.solver)
        for tick in range(301, 321):
            scene.step()
            for key, array in adapter.capture(scene.state, scene.control).items():
                assert array.numpy().tobytes() == episode["newton"][key][tick].tobytes(), (tick, key)


@pytest.mark.parametrize("substeps", [3, 4])
def test_isaaclab_cable_resumes_exactly(device, substeps):
    """An Isaac Lab VBD cable resumes bit for bit through the backend's CUDA graph and state swaps."""
    sim_cfg = SimulationCfg(
        dt=0.01,
        device=device,
        physics=NewtonCfg(
            solver_cfg=VBDSolverCfg(iterations=10),
            num_substeps=substeps,
            use_cuda_graph=True,
            deterministic_mode="run_to_run",
        ),
    )
    with build_simulation_context(sim_cfg=sim_cfg) as sim:
        ground_cfg = GroundPlaneCfg()
        ground_cfg.func("/World/Ground", ground_cfg)
        cable = CableObject(
            CableObjectCfg(
                prim_path="/World/Env_0/Cable",
                spawn=CableCfg(
                    positions=[(0.05 * index, 0.0, 0.0) for index in range(11)],
                    physics_material=CableMaterialCfg(
                        thickness=0.01, density=100.0, stretch_stiffness=1.0e6, bend_stiffness=1.0e3
                    ),
                    collision_props=[UsdPhysicsCollisionCfg(collision_enabled=True)],
                ),
                init_state=CableObjectCfg.InitialStateCfg(pos=(0.0, 0.0, 0.5), rot=(0.0, 0.2588, 0.0, 0.9659)),
            ),
            sim,
        )
        assets = cable.cfg, AssetBaseCfg(prim_path="/World/Ground")
        plan = cloner.clone_plan_from_env_0(cloner.CloneCfg(clone_template="/World/Env_{}"), assets, 1, 0.0)
        cloner.replicate(plan)
        sim.reset()
        backend = sim.backend_manager.backend
        rewind = SimRewind(
            NewtonRewindBackend(checkpoint_adapter(backend.solver), backend.state_0, backend.control),
            require_repeatable=True,
        )

        def run(count):
            poses = []
            for _ in range(count):
                sim.step(visualize=False)
                poses.append(backend.state_0.body_q.numpy().copy())
            return poses

        run(40)
        assert backend.contacts.rigid_contact_count.numpy()[0] > 0
        saved = rewind.capture(40)
        reference = run(40)
        run(15)
        rewind.restore(saved, expected_tick=40)
        for tick, (got, expected) in enumerate(zip(run(40), reference, strict=True)):
            assert got.tobytes() == expected.tobytes(), tick


def test_isaaclab_soft_body_and_cloth_resume_exactly(device):
    """An Isaac Lab soft cube and cloth resume bit for bit; a later kinematic pin makes the checkpoint stale."""
    sim_cfg = SimulationCfg(
        dt=0.01,
        device=device,
        physics=NewtonCfg(
            solver_cfg=VBDSolverCfg(iterations=5),
            num_substeps=2,
            use_cuda_graph=True,
            deterministic_mode="run_to_run",
        ),
    )
    with build_simulation_context(sim_cfg=sim_cfg) as sim:
        ground_cfg = GroundPlaneCfg()
        ground_cfg.func("/World/Ground", ground_cfg)
        sim_utils.create_prim("/World/env_0", "Xform")
        cube_cfg = DeformableObjectCfg(
            prim_path="/World/env_[^/]+/Cube",
            spawn=sim_utils.MeshCuboidCfg(
                size=(0.2, 0.2, 0.2),
                volume_deformable_props=[],
                physics_material=NewtonDeformableBodyMaterialCfg(density=500.0, k_mu=1.0e4, k_lambda=1.0e4),
            ),
            init_state=DeformableObjectCfg.InitialStateCfg(pos=(0.0, 0.0, 0.15)),
        )
        cloth_cfg = DeformableObjectCfg(
            prim_path="/World/env_[^/]+/Cloth",
            spawn=sim_utils.MeshRectangleCfg(
                size=(0.4, 0.4),
                edge_refinement=3,
                surface_deformable_props=[],
                physics_material=NewtonSurfaceDeformableBodyMaterialCfg(density=0.02, particle_radius=0.005),
            ),
            init_state=DeformableObjectCfg.InitialStateCfg(pos=(0.05, 0.0, 0.45)),
        )
        assets = cube_cfg, cloth_cfg, AssetBaseCfg(prim_path="/World/Ground")
        plan = cloner.clone_plan_from_env_0(cloner.CloneCfg(clone_template="/World/env_{}"), assets, 1, 0.0)
        cube = DeformableObject(cfg=cube_cfg, sim=sim)
        cloth = DeformableObject(cfg=cloth_cfg, sim=sim)
        cloner.replicate(plan)
        sim.reset()
        backend = sim.backend_manager.backend
        adapter = checkpoint_adapter(backend.solver)
        rewind = SimRewind(NewtonRewindBackend(adapter, backend.state_0, backend.control), require_repeatable=True)

        def run(count):
            positions = []
            for _ in range(count):
                sim.step(visualize=False)
                positions.append(backend.state_0.particle_q.numpy().copy())
            return positions

        run(40)
        assert backend.contacts.soft_contact_count.numpy()[0] > 0
        saved = rewind.capture(40)
        reference = run(40)
        run(15)
        rewind.restore(saved, expected_tick=40)
        for tick, (got, expected) in enumerate(zip(run(40), reference, strict=True)):
            assert got.tobytes() == expected.tobytes(), tick

        # Pinning vertices rewrites model masses, which a checkpoint does not hold.
        targets = torch.zeros(1, cube.max_sim_vertices_per_body, 4, device=sim.device)
        targets[..., :3] = cube.data.nodal_pos_w.torch
        cube.write_nodal_kinematic_target_to_sim_index(targets)
        cube.write_data_to_sim()
        sim.step(visualize=False)
        with pytest.raises(ValueError, match="Incompatible checkpoint model"):
            rewind.restore(saved, expected_tick=40)
        assert cloth.num_instances == 1
