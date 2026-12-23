# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Real Newton GPU checks of checkpoints for a proxy-coupled MuJoCo Warp cube resting on a VBD cable."""

from contextlib import contextmanager

import numpy as np
import pytest
import warp as wp
from isaaclab_newton.assets import CableObject
from isaaclab_newton.checkpoints import CoupledProxyCheckpoint, checkpoint_adapter
from isaaclab_newton.physics import (
    MJWarpSolverCfg,
    NewtonCfg,
    NewtonCollisionPipelineCfg,
    NewtonShapeCfg,
    VBDSolverCfg,
)
from isaaclab_newton.physics.coupling import CouplerEntryCfg, CouplerProxyCfg, CouplerProxyMappingCfg
from isaaclab_newton.sim.spawners.materials import NewtonSurfaceDeformableBodyMaterialCfg
from isaaclab_newton.simrewind import NewtonRewindBackend

import isaaclab.cloner as cloner
import isaaclab.sim as sim_utils
from isaaclab.assets import (
    AssetBaseCfg,
    CableObjectCfg,
    DeformableObject,
    DeformableObjectCfg,
    RigidObject,
    RigidObjectCfg,
)
from isaaclab.sim import GroundPlaneCfg, SimulationCfg, UsdPhysicsCollisionCfg, build_simulation_context
from isaaclab.sim.spawners.materials import CableMaterialCfg
from isaaclab.sim.spawners.shapes import CableCfg
from isaaclab.simrewind import SimRewind
from isaaclab.test.utils import DeviceScope, test_devices

pytestmark = [pytest.mark.integration, pytest.mark.parametrize("device", test_devices(DeviceScope.CUDA))]


@contextmanager
def _cube_on_cable(device, collide_interval=None, deterministic_mode="not_guaranteed"):
    """Build a cube (MuJoCo Warp) settling onto a cable (VBD), coupled by a proxy of the cube in the cable solver."""
    sim_cfg = SimulationCfg(
        dt=0.01,
        device=device,
        physics=NewtonCfg(
            solver_cfg=CouplerProxyCfg(
                entries=[
                    CouplerEntryCfg(name="rigid", solver_cfg=MJWarpSolverCfg(), bodies=[r"/World/Env_.*/Cube"]),
                    CouplerEntryCfg(
                        name="cable",
                        solver_cfg=VBDSolverCfg(iterations=10),
                        bodies=[r"/World/Env_.*/Cable"],
                        include_static_shapes=True,
                    ),
                ],
                proxies=[
                    CouplerProxyMappingCfg(
                        source="rigid",
                        destination="cable",
                        bodies=[r"/World/Env_.*/Cube"],
                        collide_interval=collide_interval,
                    )
                ],
            ),
            default_shape_cfg=NewtonShapeCfg(ke=2.5e3, kd=100.0, mu=1.0),
            deterministic_mode=deterministic_mode,
            num_substeps=4,
            use_cuda_graph=True,
        ),
    )
    with build_simulation_context(sim_cfg=sim_cfg) as sim:
        assets = _populate(sim)  # noqa: F841 - keep the assets alive while stepping
        yield sim


def _populate(sim):
    ground_cfg = GroundPlaneCfg()
    ground_cfg.func("/World/Ground", ground_cfg)
    cable = CableObject(
        CableObjectCfg(
            prim_path="/World/Env_0/Cable",
            spawn=CableCfg(
                positions=[(-0.25 + 0.05 * index, 0.0, 0.0) for index in range(11)],
                physics_material=CableMaterialCfg(
                    thickness=0.02, density=300.0, stretch_stiffness=1.0e6, bend_stiffness=1.0e3
                ),
                collision_props=[UsdPhysicsCollisionCfg(collision_enabled=True)],
            ),
            init_state=CableObjectCfg.InitialStateCfg(pos=(0.0, 0.0, 0.03)),
        ),
        sim,
    )
    cube = RigidObject(
        RigidObjectCfg(
            prim_path="/World/Env_0/Cube",
            spawn=sim_utils.CuboidCfg(
                size=(0.1, 0.1, 0.1),
                rigid_props=sim_utils.UsdPhysicsRigidBodyCfg(),
                mass_props=sim_utils.MassCfg(mass=0.5),
                collision_props=sim_utils.UsdPhysicsCollisionCfg(),
            ),
            init_state=RigidObjectCfg.InitialStateCfg(pos=(0.05, 0.0, 0.1)),
        ),
        sim,
    )
    assets = cable.cfg, cube.cfg, AssetBaseCfg(prim_path="/World/Ground")
    cloner.replicate(cloner.clone_plan_from_env_0(cloner.CloneCfg(clone_template="/World/Env_{}"), assets, 1, 0.0))
    sim.reset()
    return cable, cube


@contextmanager
def _cube_on_cloth(device):
    """Build a cube (MuJoCo Warp) dropped onto a cloth (VBD) on the ground, coupled by a proxy of the cube."""
    sim_cfg = SimulationCfg(
        dt=0.01,
        device=device,
        physics=NewtonCfg(
            solver_cfg=CouplerProxyCfg(
                entries=[
                    CouplerEntryCfg(name="rigid", solver_cfg=MJWarpSolverCfg(), bodies=[r"/World/env_.*/Cube"]),
                    CouplerEntryCfg(
                        name="soft",
                        solver_cfg=VBDSolverCfg(iterations=10),
                        all_particles=True,
                        include_static_shapes=True,
                    ),
                ],
                proxies=[
                    CouplerProxyMappingCfg(
                        source="rigid",
                        destination="soft",
                        bodies=[r"/World/env_.*/Cube"],
                        collide_interval=1,
                        collision_pipeline=NewtonCollisionPipelineCfg(enable_rigid_soft_full_surface_contact=True),
                    )
                ],
            ),
            deterministic_mode="run_to_run",
            num_substeps=4,
            use_cuda_graph=True,
        ),
    )
    with build_simulation_context(sim_cfg=sim_cfg) as sim:
        ground_cfg = GroundPlaneCfg()
        ground_cfg.func("/World/Ground", ground_cfg)
        sim_utils.create_prim("/World/env_0", "Xform")
        cloth_cfg = DeformableObjectCfg(
            prim_path="/World/env_[^/]+/Cloth",
            spawn=sim_utils.MeshRectangleCfg(
                size=(0.6, 0.6),
                edge_refinement=5,
                surface_deformable_props=[],
                physics_material=NewtonSurfaceDeformableBodyMaterialCfg(density=0.02, particle_radius=0.005),
            ),
            init_state=DeformableObjectCfg.InitialStateCfg(pos=(0.0, 0.0, 0.05)),
        )
        cube_cfg = RigidObjectCfg(
            prim_path="/World/env_[^/]+/Cube",
            spawn=sim_utils.CuboidCfg(
                size=(0.3, 0.3, 0.1),
                rigid_props=sim_utils.UsdPhysicsRigidBodyCfg(),
                mass_props=sim_utils.MassCfg(mass=0.05),
                collision_props=sim_utils.UsdPhysicsCollisionCfg(),
            ),
            init_state=RigidObjectCfg.InitialStateCfg(pos=(0.03, 0.02, 0.2)),
        )
        assets = cloth_cfg, cube_cfg, AssetBaseCfg(prim_path="/World/Ground")
        plan = cloner.clone_plan_from_env_0(cloner.CloneCfg(clone_template="/World/env_{}"), assets, 1, 0.0)
        DeformableObject(cfg=cloth_cfg, sim=sim)
        RigidObject(cube_cfg, sim)
        cloner.replicate(plan)
        sim.reset()
        yield sim


def test_cube_on_cloth_resumes_bit_for_bit(device):
    """A coupled cloth with full-surface contacts on the cube proxy resumes exactly in run-to-run mode."""
    with _cube_on_cloth(device) as sim:
        backend = sim.backend_manager.backend
        rewind_backend = NewtonRewindBackend.from_manager(sim.backend_manager)
        rewind = SimRewind(rewind_backend, require_repeatable=True)

        def run(count):
            for _ in range(count):
                sim.step(visualize=False)
            return {name: value.numpy() for name, value in rewind_backend.capture().items()}

        start = run(40)
        saved = rewind.capture(40)
        reference = run(40)
        contacts = backend.solver.get_proxy_contacts("rigid", "soft")
        assert contacts.soft_contact_count.numpy()[0] > 100  # the cube proxy rests on many cloth contacts
        assert not np.array_equal(reference["state.body_q"], start["state.body_q"])
        for _ in range(3):
            rewind.restore(saved, expected_tick=40)
            resumed = run(40)
            assert all(np.array_equal(resumed[name], reference[name]) for name in reference)


def test_cube_on_cable_resumes(device):
    """A coupled resume repeats the original run bit for bit; leaving any saved group stale makes it diverge."""
    with _cube_on_cable(device, deterministic_mode="run_to_run") as sim:
        backend = sim.backend_manager.backend
        adapter = checkpoint_adapter(backend.solver)
        assert isinstance(adapter, CoupledProxyCheckpoint)
        rewind = SimRewind(NewtonRewindBackend(adapter, backend.state_0, backend.control), require_repeatable=True)
        assert rewind.capabilities.engine == "newton.coupled_proxy"

        def run(count):
            poses = []
            for _ in range(count):
                sim.step(visualize=False)
                poses.append(backend.state_0.body_q.numpy().astype(np.float64))
            return np.stack(poses)

        run(60)
        saved = rewind.capture(60)
        reference = run(40)
        end = {name: value.numpy() for name, value in adapter.capture(backend.state_0, backend.control).items()}
        stale = adapter.capture(backend.state_0, backend.control)
        for _ in range(3):
            rewind.restore(saved, expected_tick=60)
            assert np.array_equal(run(40), reference)
            resumed = adapter.capture(backend.state_0, backend.control)
            assert all(np.array_equal(resumed[name].numpy(), end[name]) for name in end)

        mujoco = adapter._entries["rigid"]
        for group in ("state", "rigid", "cable", "proxy0"):
            rewind.restore(saved, expected_tick=60)
            live = adapter._fields(backend.state_0, backend.control)
            for name, value in live.items():
                if name.split(".")[0] == group:
                    wp.copy(value, stale[name])
            if group == "rigid":
                integration = stale["rigid.integration_v1"]
                mujoco.mjwarp.set_state(
                    mujoco.solver.mjw_model, mujoco.solver.mjw_data, integration, mujoco.mjwarp.State.INTEGRATION
                )
            assert np.abs(run(40) - reference).max() > 1.0e-3, group


def test_default_mode_reports_unrepeatable_replays(device):
    """Without a deterministic mode the contacts are unordered, so the adapter does not promise exact replays."""
    with _cube_on_cable(device) as sim:
        assert not checkpoint_adapter(sim.backend_manager.backend.solver).repeatable


def test_proxy_contacts_refreshed_less_often_are_rejected(device):
    """Proxy contacts kept across steps are not in the checkpoint."""
    with _cube_on_cable(device, collide_interval=2) as sim:
        with pytest.raises(NotImplementedError, match="refreshed every step"):
            checkpoint_adapter(sim.backend_manager.backend.solver)
