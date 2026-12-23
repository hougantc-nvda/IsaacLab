# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Checks of the physics frames the Newton window records, scrubs and resumes from, on real falling scenes."""

from contextlib import closing, contextmanager
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock

import h5py
import numpy as np
import pytest

pytest.importorskip("newton")
from isaaclab_newton.assets import CableObject
from isaaclab_newton.physics import MJWarpSolverCfg, NewtonCfg, VBDSolverCfg, XPBDSolverCfg
from isaaclab_newton.recorders import NewtonCheckpointRecorder
from isaaclab_newton.sim.spawners.materials import (
    NewtonDeformableBodyMaterialCfg,
    NewtonSurfaceDeformableBodyMaterialCfg,
)
from isaaclab_newton.simrewind import NewtonRewindBackend
from isaaclab_visualizers.newton import NewtonGLBackendCfg
from isaaclab_visualizers.newton.newton_timeline import PhysicsTimeline
from isaaclab_visualizers.newton.newton_visualizer import NewtonGLVisualizer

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
from isaaclab.managers import RecorderManager, RecorderManagerBaseCfg, RecorderTermCfg
from isaaclab.sim import GroundPlaneCfg, SimulationCfg, UsdPhysicsCollisionCfg, build_simulation_context
from isaaclab.sim.spawners.materials import CableMaterialCfg
from isaaclab.sim.spawners.shapes import CableCfg
from isaaclab.test.utils import DeviceScope, test_devices
from isaaclab.utils import configclass
from isaaclab.visualizers import VisualizerCfg

on_cuda = pytest.mark.parametrize("device", test_devices(DeviceScope.CUDA))


@configclass
class _CheckpointCfg(RecorderManagerBaseCfg):
    newton = RecorderTermCfg(class_type=NewtonCheckpointRecorder)


@contextmanager
def _falling_cube(device, solver_cfg):
    """Build a cube that repeatably falls onto the ground; yield the simulation, its timeline, a stepper and pose."""
    physics = NewtonCfg(solver_cfg=solver_cfg, deterministic_mode="run_to_run")
    sim_cfg = SimulationCfg(dt=0.01, device=device, physics=physics)
    with build_simulation_context(sim_cfg=sim_cfg) as sim:
        ground_cfg = GroundPlaneCfg()
        ground_cfg.func("/World/Ground", ground_cfg)
        cube = RigidObject(
            RigidObjectCfg(
                prim_path="/World/Env_0/Cube",
                spawn=sim_utils.CuboidCfg(
                    size=(0.1, 0.1, 0.1),
                    rigid_props=sim_utils.UsdPhysicsRigidBodyCfg(),
                    mass_props=sim_utils.MassCfg(mass=0.5),
                    collision_props=sim_utils.UsdPhysicsCollisionCfg(),
                ),
                init_state=RigidObjectCfg.InitialStateCfg(pos=(0.0, 0.0, 0.2)),
            ),
            sim,
        )
        assets = cube.cfg, AssetBaseCfg(prim_path="/World/Ground")
        cloner.replicate(cloner.clone_plan_from_env_0(cloner.CloneCfg(clone_template="/World/Env_{}"), assets, 1, 0.0))
        sim.reset()
        timeline = PhysicsTimeline(sim)

        def pose():
            return sim.backend_manager.backend.state_0.body_q.numpy().copy()

        def step(count=1, after_step=timeline.update):
            poses = []
            for _ in range(count):
                sim.step(visualize=False)
                after_step()
                poses.append(pose())
            return poses

        yield sim, timeline, step, pose


@pytest.mark.integration
@on_cuda
def test_scrubbing_restores_a_frame_and_resuming_replaces_the_later_ones(device):
    """A frame puts its physics back; stepping from it replaces what followed, and repeats the recorded step."""
    with _falling_cube(device, MJWarpSolverCfg()) as (sim, timeline, step, pose):
        timeline.recording = True
        poses = step(8)
        assert (len(timeline), timeline.cursor) == (8, 7)
        assert timeline.seconds(2) == pytest.approx(0.02)

        scene = sim.get_scene_data_provider().backend
        published = scene.transforms_timestamp, scene.geometry_timestamp
        timeline.seek(2)
        assert pose().tobytes() == poses[2].tobytes()
        # renderers and sensors re-read bodies and particles only when these move
        assert scene.transforms_timestamp > published[0] and scene.geometry_timestamp > published[1]
        assert (len(timeline), timeline.cursor) == (8, 2)  # scrubbing alone keeps the later frames

        resumed = step(5)
        assert (len(timeline), timeline.cursor) == (8, 7)
        assert resumed[-1].tobytes() == poses[7].tobytes()  # the resumed run ends on the recorded last frame


@pytest.mark.integration
@on_cuda
@pytest.mark.parametrize("capacity", [2, 3])
def test_unrecorded_live_physics_stays_reachable_at_the_frame_limit(device, monkeypatch, capacity):
    """Repeated off-frame seeks keep the selected checkpoint and the live tail within the device limit."""
    monkeypatch.setattr(PhysicsTimeline, "MAX_FRAMES", capacity)
    with _falling_cube(device, MJWarpSolverCfg()) as (_sim, timeline, step, pose):
        timeline.recording = True
        poses = step(5)
        assert len(timeline) == capacity

        timeline.recording = False
        selected = poses[1 - capacity]
        for index in (1, 0, 0):  # evict before the selection first, then spare the oldest frame
            live = step(2)[-1]
            assert not timeline.on_frame
            timeline.seek(index)
            assert (len(timeline), timeline.cursor) == (capacity, 0)
            assert pose().tobytes() == selected.tobytes()
            timeline.seek(len(timeline) - 1)
            assert pose().tobytes() == live.tobytes()

        live = step()[-1]
        timeline.seek(len(timeline))  # select the not-yet-recorded live tail directly
        assert (len(timeline), timeline.cursor) == (capacity, capacity - 1)
        assert pose().tobytes() == live.tobytes()


@pytest.mark.integration
@on_cuda
def test_a_recorded_take_scrubs_and_resumes_to_its_last_frame(device, tmp_path, monkeypatch):
    """A take written by the checkpoint recorder loads from its file, restores any row and replays to its end."""
    with _falling_cube(device, MJWarpSolverCfg()) as (sim, timeline, step, pose):
        env = SimpleNamespace(
            num_envs=1,
            device=device,
            sim=sim,
            cfg=SimpleNamespace(
                decimation=1, sim=SimpleNamespace(dt=0.01, render_interval=1), scene=SimpleNamespace(num_envs=1)
            ),
        )
        manager = RecorderManager(_CheckpointCfg(dataset_export_dir_path=str(tmp_path)), env)
        try:
            manager.record_post_reset([0])
            poses = [pose()] + step(30, after_step=manager.record_post_physics_decimation_step)
            manager.export_episodes([0])
        finally:
            manager.close()
        assert poses[30][0, 2] == pytest.approx(0.05, abs=0.01)  # the cube came to rest on the ground

        with pytest.raises(FileNotFoundError):
            timeline.load_take(tmp_path / "missing.hdf5")
        timeline.load_take(tmp_path / "dataset.hdf5")
        assert (len(timeline), timeline.cursor) == (31, 0)
        assert pose().tobytes() == poses[0].tobytes()

        timeline.seek(12)
        assert pose().tobytes() == poses[12].tobytes()
        assert step(18)[-1].tobytes() == poses[30].tobytes()
        assert len(timeline) == 13  # resuming from a take's row replaces the rows after it

        with h5py.File(tmp_path / "other.hdf5", "w") as file:  # a take of another model
            file.copy(h5py.File(tmp_path / "dataset.hdf5")["data"], "data")
            file["data/demo_0/newton/model_sha256"][...] = 0
        live = pose()
        with pytest.raises(ValueError, match="model or runtime"):
            timeline.load_take(tmp_path / "other.hdf5")
        assert len(timeline) == 13 and pose().tobytes() == live.tobytes()

        # Branch from a file row: both retained file rows are independent of the two device slots.
        monkeypatch.setattr(PhysicsTimeline, "MAX_FRAMES", 2)
        timeline.seek(1)
        timeline.recording = True
        step(2)
        timeline.recording = False
        live = step()[-1]
        for row in (0, 1):
            timeline.seek(row)
            assert len(timeline) == 4 and pose().tobytes() == poses[row].tobytes()
        timeline.seek(3)
        assert pose().tobytes() == live.tobytes()


@pytest.mark.integration
@on_cuda
def test_lerobot_checkpoint_resumes_uninterrupted_physics(device, tmp_path):
    """Seek a stored free-fall checkpoint and reproduce every subsequent tick, including contact."""
    pytest.importorskip("lerobot.datasets.lerobot_dataset")
    from episode_io import NumpyAdapter, Recorder
    from episode_io.lerobot import LeRobotWriter

    with _falling_cube(device, MJWarpSolverCfg()) as (sim, timeline, step, pose):
        env = SimpleNamespace(num_envs=1, device=device, sim=sim)
        term = NewtonCheckpointRecorder(RecorderTermCfg(class_type=NewtonCheckpointRecorder), env)
        dt = sim.get_physics_dt()
        header = {
            "timing": {"physics_dt_s": dt},
            "serialization": {"version": 1, "terms": {"newton": term.recording_descriptor()}},
        }

        def copy_row(sample):
            stream, fields = sample
            assert stream == "newton"
            return {name: field[0].cpu().numpy().copy() for name, field in fields.items()}

        def checkpoint():
            return copy_row(term.record_post_physics_decimation_step())

        rows = [copy_row(term.record_post_reset([0]))]
        poses = [pose()] + step(30, after_step=lambda: rows.append(checkpoint()))
        assert poses[-1][0, 2] == pytest.approx(0.05, abs=0.01)

        def write_take(root, ticks):
            adapter = NumpyAdapter(episode_id="0", task="fall", policy_fields=("actions",))
            writer = LeRobotWriter(
                root,
                fps=100,
                stride=1,
                task="fall",
                robot_type="cube",
                names={"action": ["idle"], "observation.state": ["height"]},
            )
            with closing(writer):
                capture = Recorder(adapter, writer.write, dt)
                fields = {f"newton/{name}": np.stack([rows[i][name] for i in ticks]) for name in rows[0]}
                indices = dict.fromkeys(fields, ticks)
                controls = list(range(ticks[-1]))
                fields["actions"] = np.zeros((len(controls), 1), dtype=np.float32)
                fields["observation.state"] = np.array([[poses[i][0, 2]] for i in controls], dtype=np.float32)
                indices.update({"actions": controls, "observation.state": controls})
                capture.write(fields, indices)
                writer.finish(header, capture.manifest())

        def assert_tick(i):
            assert pose().tobytes() == poses[i].tobytes()
            actual = checkpoint()
            assert actual.keys() == rows[i].keys()
            for name, expected in rows[i].items():
                assert actual[name].tobytes() == expected.tobytes(), (i, name)

        write_take(tmp_path / "dense", list(range(len(rows))))
        write_take(tmp_path / "sparse", [0, 2, 4])
        timeline.load_take(tmp_path / "dense", episode="demo_0")
        assert (timeline.cursor, len(timeline)) == (0, len(rows))
        assert_tick(0)

        timeline.seek(8)
        with pytest.raises(ValueError):
            timeline.load_take(tmp_path / "sparse", episode="demo_0")
        assert (timeline.cursor, len(timeline)) == (8, len(rows))
        assert_tick(8)
        timeline.seek(12)
        assert_tick(12)
        for i in range(13, len(rows)):
            step()
            assert_tick(i)


@contextmanager
def _vbd_simulation(device, iterations, substeps):
    physics = NewtonCfg(
        solver_cfg=VBDSolverCfg(iterations=iterations),
        num_substeps=substeps,
        use_cuda_graph=True,
        deterministic_mode="run_to_run",
    )
    with build_simulation_context(sim_cfg=SimulationCfg(dt=0.01, device=device, physics=physics)) as sim:
        ground_cfg = GroundPlaneCfg()
        ground_cfg.func("/World/Ground", ground_cfg)
        yield sim


@contextmanager
def _falling_cable(device):
    """Build a tilted VBD cable that falls onto the ground; yield the simulation."""
    with _vbd_simulation(device, iterations=10, substeps=3) as sim:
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
        cloner.replicate(cloner.clone_plan_from_env_0(cloner.CloneCfg(clone_template="/World/Env_{}"), assets, 1, 0.0))
        sim.reset()
        yield sim


@contextmanager
def _falling_soft_cube_and_cloth(device):
    """Build a VBD soft cube that falls onto the ground and a cloth that falls onto the cube; yield the simulation."""
    with _vbd_simulation(device, iterations=5, substeps=2) as sim:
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
        DeformableObject(cfg=cube_cfg, sim=sim)
        DeformableObject(cfg=cloth_cfg, sim=sim)
        cloner.replicate(plan)
        sim.reset()
        yield sim


@pytest.mark.integration
@on_cuda
@pytest.mark.parametrize("scene", [_falling_cable, _falling_soft_cube_and_cloth])
def test_vbd_scenes_resume_to_the_recorded_last_frame_bit_for_bit(device, scene, tmp_path):
    """A VBD cable, soft cube and cloth in contact replay from the window's recording, and from a take on disk."""
    with scene(device) as sim:
        rewind = NewtonRewindBackend.from_manager(sim.backend_manager)
        timeline = PhysicsTimeline(sim)

        def frame():
            return {name: array.numpy().tobytes() for name, array in rewind.capture().items()}

        def run(count, after_step=lambda: None):
            for _ in range(count):
                sim.step(visualize=False)
                after_step()

        run(40)
        contacts = sim.backend_manager.backend.contacts
        assert contacts.rigid_contact_count.numpy()[0] + contacts.soft_contact_count.numpy()[0] > 0

        timeline.recording = True
        run(30, timeline.update)
        last = frame()
        timeline.seek(10)  # the frame after step 11
        run(19, timeline.update)
        assert frame() == last
        timeline.recording = False

        env = SimpleNamespace(
            num_envs=1,
            device=device,
            sim=sim,
            cfg=SimpleNamespace(
                decimation=1, sim=SimpleNamespace(dt=0.01, render_interval=1), scene=SimpleNamespace(num_envs=1)
            ),
        )
        manager = RecorderManager(_CheckpointCfg(dataset_export_dir_path=str(tmp_path)), env)
        try:
            manager.record_post_reset([0])
            run(30, manager.record_post_physics_decimation_step)
            manager.export_episodes([0])
        finally:
            manager.close()
        run(5, timeline.update)
        timeline.load_take(tmp_path / "dataset.hdf5")
        assert (len(timeline), timeline.cursor) == (31, 0)
        timeline.seek(10)  # the row after step 10
        run(20, timeline.update)
        with h5py.File(tmp_path / "dataset.hdf5") as dataset:
            assert frame() == {name: rows[30].tobytes() for name, rows in dataset["data/demo_0/newton"].items()}


@pytest.mark.integration
@on_cuda
def test_a_solver_without_checkpoints_is_not_recorded(device):
    """A solver the checkpoints do not cover says why, and recording leaves the timeline empty."""
    with _falling_cube(device, XPBDSolverCfg()) as (_sim, timeline, step, _pose):
        timeline.recording = True
        step(2)
        assert "MuJoCo Warp" in timeline.unsupported
        assert len(timeline) == 0


def test_window_controls_leave_restoring_and_loading_to_the_next_display_step():
    """The slider holds the simulation and asks for its frame; Load Take asks for the typed take."""
    visualizer = NewtonGLVisualizer(VisualizerCfg(backend=NewtonGLBackendCfg()))
    visualizer.timeline = MagicMock(unsupported="", recording=True, cursor=5, on_frame=True)
    visualizer.timeline.__len__.return_value = 6
    visualizer.timeline.seconds.return_value = 0.5
    visualizer._viewer = SimpleNamespace(_paused_training=False, _paused=True)
    imgui = Mock()
    imgui.button.side_effect = lambda label: label == "Load Take"
    imgui.is_item_hovered.return_value = False
    imgui.input_text_with_hint.return_value = (True, "/takes/session")
    imgui.slider_int.return_value = (True, 2)

    visualizer._draw_timeline_controls(imgui)

    assert visualizer._timeline_seek == 2
    assert visualizer._viewer._paused_training and not visualizer._viewer._paused
    assert visualizer._take_request == "/takes/session"
    visualizer.timeline.seek.assert_not_called()
    visualizer.timeline.load_take.assert_not_called()


def test_failed_load_warning_survives_until_draw_and_clears_on_successful_load(monkeypatch):
    """An ordinary update between a failed load and the next window draw must not hide its warning."""
    visualizer = NewtonGLVisualizer(VisualizerCfg(backend=NewtonGLBackendCfg()))
    visualizer._is_initialized = True
    visualizer._runtime_headless = False
    visualizer._viewer = SimpleNamespace()
    visualizer.timeline = MagicMock(unsupported="", recording=False)
    visualizer.timeline.load_take.side_effect = [ValueError("Incompatible take"), None]
    imgui = Mock()
    imgui.button.return_value = imgui.is_item_hovered.return_value = False
    imgui.input_text_with_hint.return_value = (False, "")
    draw = Mock(side_effect=lambda: visualizer._draw_timeline_controls(imgui))
    monkeypatch.setattr(visualizer, "_render_frame", draw)
    warning = Mock()
    monkeypatch.setattr("isaaclab_visualizers.newton.newton_visualizer.hud_warning", warning)

    visualizer._last_present_time = float("inf")  # no draw due on the failed load's step
    visualizer._take_request = "bad-take"
    visualizer.step(0.01)
    draw.assert_not_called()

    visualizer._last_present_time = float("-inf")
    visualizer.step(0.01)
    visualizer.timeline.update.assert_called_once_with()
    draw.assert_called_once_with()
    warning.assert_called_once_with(imgui, "Incompatible take")

    visualizer._take_request = "good-take"
    visualizer._last_present_time = float("-inf")
    visualizer.step(0.01)
    visualizer.timeline.load_take.assert_called_with("good-take")
    assert draw.call_count == 2
    warning.assert_called_once()  # the recovery draw no longer shows the warning
