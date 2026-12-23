# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Exercise a scaled, animated hierarchy through the standalone motion player's CLI."""

import importlib.util
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import h5py
import numpy as np
import pytest

from pxr import Usd, UsdGeom, Vt

pytestmark = pytest.mark.ov


@pytest.mark.skipif(importlib.util.find_spec("ovstage") is None, reason="Requires the native OVStage runtime")
def test_play_scaled_nested_bodies_without_physics(tmp_path):
    # The path map can publish a child ahead of its moving parent. Accumulating either the
    # parent's translation or its scale a second time breaks the derived world transform.
    stage = Usd.Stage.CreateNew(str(tmp_path / "scene.usdc"))
    paths = ["/World/Parent/Child", "/World/Parent"]
    for path in reversed(paths):
        UsdGeom.Cube.Define(stage, path).AddScaleOp().Set((2, 3, 4))
    stage.GetRootLayer().customLayerData = {
        "motionBodyPaths": Vt.StringArray(paths),
        "controlDecimation": 1,
        "physicsDt": 1 / 120,
    }
    stage.GetRootLayer().Save()
    poses = np.zeros((2, 2, 7), dtype=np.float32)
    poses[..., 6] = 1
    poses[1, :, 0] = [3, 7]
    poses[1, 0, 5:] = np.sqrt(0.5)
    with h5py.File(tmp_path / "episodes.hdf5", "w") as dataset:
        demo = dataset.create_group("data/demo_0")
        demo["motion/poses"] = poses
        demo["motion/seconds"] = [0, 1 / 120]
        # Visual-only recording. A player must not need commands to determine its length.
    player = Path(__file__).resolve().parents[3] / "scripts/tools/play_rigid_motion.py"
    # Make the physics backend unavailable even when the test environment has it installed.
    command = (
        "import runpy, sys; sys.modules['newton'] = None; sys.argv.pop(0); "
        "runpy.run_path(sys.argv[0], run_name='__main__')"
    )
    subprocess.run([sys.executable, "-c", command, str(player), str(tmp_path), "--verify"], check=True)
    frame_log = tmp_path / "frames.csv"
    with h5py.File(tmp_path / "episodes.hdf5", "r+") as dataset:
        dataset["data/demo_0/motion/poses"][1, 0, 0] = np.nan
    result = subprocess.run(
        [sys.executable, "-c", command, str(player), str(tmp_path), "--verify", "--frame-log", str(frame_log)],
        capture_output=True,
        text=True,
    )
    assert result.returncode != 0 and "Non-finite pose at step 1" in result.stderr
    assert not frame_log.exists()


def test_post_reset_header_describes_selected_terms(tmp_path, monkeypatch):
    """The first reset publishes application semantics alongside the live motion layout."""
    from isaaclab_ov import motion_recording

    from isaaclab.managers.recorder_manager import RecorderTerm, RecorderTermCfg
    from isaaclab.utils import configclass

    class TargetRecorder(RecorderTerm):
        def recording_descriptor(self):
            return {"stream": "target", "frame": "tool"}

    @configclass
    class ApplicationCfg(motion_recording.MotionRecordingCfg):
        record_target = RecorderTermCfg(class_type=TargetRecorder)
        record_unused = RecorderTermCfg(class_type=TargetRecorder)

    selected = ("record_motion", "record_target", "record_actions")
    cfg = motion_recording.motion_recording_cfg(
        tmp_path, cfg_type=ApplicationCfg, enabled_terms=selected, application_metadata={"controller": "arm"}
    )
    paths = ("/World/Arm", "/World/Tool")
    provider = SimpleNamespace(backend=SimpleNamespace(transform_paths=paths))
    env = SimpleNamespace(
        sim=SimpleNamespace(
            get_scene_data_provider=lambda: provider, backend_manager=SimpleNamespace(get_simulation_time=lambda: 0.0)
        ),
        scene=SimpleNamespace(stage=Usd.Stage.CreateInMemory()),
        num_envs=1,
        physics_dt=0.01,
        cfg=SimpleNamespace(decimation=2),
    )
    terms = {name: term.class_type(term, env) for name, term in vars(cfg).items() if isinstance(term, RecorderTermCfg)}
    headers = []
    env.recorder_manager = SimpleNamespace(
        cfg=cfg, active_terms=list(terms), get_term=terms.__getitem__, set_recording_metadata=headers.append
    )
    motion = terms["record_motion"]
    monkeypatch.setattr(motion_recording, "_save_scene", lambda *args: None)
    monkeypatch.setattr(motion, "_sample", lambda: (None, None))
    motion.record_post_reset([0])

    (header,) = headers
    assert header["application"] == {"controller": "arm"}
    assert header["poses"]["body_paths"] == paths
    assert set(header["configuration"]["terms"]) == set(selected)
    assert header["serialization"] == {
        "version": 1,
        "terms": {
            "record_motion": {
                "stream": "motion",
                "cadence": "reset_and_every_physics_tick",
                "fields": [
                    {"name": "poses", "shape": [2, 7], "dtype": "float32"},
                    {"name": "seconds", "shape": [], "dtype": "float64"},
                ],
            },
            "record_target": {"stream": "target", "frame": "tool"},
            "record_actions": None,
        },
    }


def test_explicit_motion_term_selection(tmp_path):
    """Omitting a term disables capture. Misspelled terms must not silently change the recording."""
    from isaaclab_ov.motion_recording import MotionRecordingCfg, motion_recording_cfg

    from isaaclab.managers.recorder_manager import RecorderTerm, RecorderTermCfg
    from isaaclab.utils import configclass

    class MarkerRecorder(RecorderTerm):
        def record_post_step(self):
            return "marker", self._env.episode_length_buf

    @configclass
    class ApplicationRecordingCfg(MotionRecordingCfg):
        record_marker = RecorderTermCfg(class_type=MarkerRecorder)

    output = tmp_path / "recording"
    with pytest.raises(ValueError, match="Unknown recording terms"):
        motion_recording_cfg(output, enabled_terms=("record_motion", "recod_actions"))
    with pytest.raises(ValueError, match="requires record_motion"):
        motion_recording_cfg(output, enabled_terms=("record_actions",))
    cfg = motion_recording_cfg(
        output,
        cfg_type=ApplicationRecordingCfg,
        enabled_terms=("record_motion", "record_marker"),
        application_metadata={"controller": "arm"},
    )
    assert isinstance(cfg, ApplicationRecordingCfg) and cfg.record_marker.class_type is MarkerRecorder
    assert cfg.record_motion.application_metadata == {"controller": "arm"}
    assert cfg.record_actions is None and cfg.record_motion is not None
    assert not output.exists()  # Config construction must not reserve output or start recording.
    writer = cfg.dataset_file_handler_class_type()
    try:
        writer.create(str(output / "episodes"))
    finally:
        writer.close()
    scene = output / "scene.usdc"
    scene.write_bytes(b"existing scene")
    retry = cfg.dataset_file_handler_class_type()
    try:
        with pytest.raises(FileExistsError):
            retry.create(str(output / "episodes"))
    finally:
        retry.close()
    assert scene.read_bytes() == b"existing scene"


def test_output_rate_selects_recorded_steps_from_time():
    """A 50 Hz sensor on a 120 Hz recording alternates strides and keeps exact boundary steps."""
    from isaaclab_ov.motion_playback import steps_at_rate

    dt = 1 / 120
    times = np.arange(16) * dt
    times[12] = np.nextafter(times[12], 0)
    assert list(steps_at_rate(times, 50, dt)) == [0, 3, 5, 8, 10, 12, 15]
    with pytest.raises(ValueError, match="no faster"):
        steps_at_rate(times, 240, dt)


def test_render_retry_recovers_renderer_clock(monkeypatch):
    """A renderer that advances too far on one step can retry the same recorded frame."""
    from isaaclab_ov.motion_playback import RigidMotionPlayback

    monkeypatch.setitem(sys.modules, "ovrtx", SimpleNamespace(Device=SimpleNamespace(CPU="cpu")))
    pixels = np.array([1, 2, 3, 255], dtype=np.uint8)
    mapping = SimpleNamespace(
        __dlpack__=pixels.__dlpack__, __dlpack_device__=pixels.__dlpack_device__, wait=lambda: None, unmap=lambda: None
    )

    class RenderResult(dict):
        pass

    class Renderer:
        clock = 0.0
        overshoot = 0.01

        def reset(self, *, time):
            self.clock = time

        def step(self, *, delta_time, **kwargs):
            self.clock += delta_time + self.overshoot
            self.overshoot = 0.0
            frame = SimpleNamespace(render_vars={"color": SimpleNamespace(map=lambda **_: mapping)})
            result = RenderResult(camera=SimpleNamespace(frames=[frame]))
            result.simulation_end_time = self.clock
            return result

    playback = RigidMotionPlayback.__new__(RigidMotionPlayback)
    playback.times = np.array([0.0, 0.02])
    playback.frame_index = 1
    playback._renderer = Renderer()
    playback._last_render_time = 0.0
    playback._reset_render_history = False
    playback._ordinal = 1
    playback._products = {"camera": ("camera", "color", None)}
    playback._resolutions = {"camera": (1, 1)}
    with pytest.raises(RuntimeError, match="Renderer clock"):
        playback.render("camera")
    np.testing.assert_array_equal(playback.render("camera")["camera"], pixels.reshape(1, 1, 4))


def test_render_camera_subsets_at_app_selected_steps(tmp_path):
    """Changing the requested cameras or pausing on a step preserves the scene time and view."""
    ovrtx = pytest.importorskip("ovrtx")
    pytest.importorskip("ovstage")
    import warp as wp

    if not wp.is_cuda_available():
        pytest.skip("OVRTX rendering requires CUDA")
    ovrtx.register_schema_paths()
    from isaaclab_ov.motion_playback import PlaybackCamera, RigidMotionPlayback

    from pxr import Gf, Sdf, UsdLux

    stage = Usd.Stage.CreateNew(str(tmp_path / "scene.usdc"))
    cube = UsdGeom.Cube.Define(stage, "/Cube")
    cube.CreateSizeAttr(1.0)
    UsdLux.DomeLight.Define(stage, "/Light").CreateIntensityAttr(1000.0)
    near_path = "/MotionPreview/Sensor_0/Camera"
    near = UsdGeom.Camera.Define(stage, near_path)
    near.AddTranslateOp().Set(Gf.Vec3d(2, 0, 4))
    # Its collection cadence would otherwise suppress irregular playback captures.
    near.GetPrim().CreateAttribute("omni:sensor:frameRate", Sdf.ValueTypeNames.Double2).Set(Gf.Vec2d(1, 1))
    far = UsdGeom.Camera.Define(stage, "/Far")
    far.AddTranslateOp().Set(Gf.Vec3d(2, 0, 4))
    stage.GetRootLayer().customLayerData = {
        "motionBodyPaths": Vt.StringArray(["/Cube"]),
        "controlDecimation": 2,
        "physicsDt": 1 / 120,
    }
    stage.GetRootLayer().Save()
    poses = np.zeros((5, 1, 7), dtype=np.float32)
    poses[:, 0, 0] = [-2, -2, -1, 0, 2]
    poses[..., 6] = 1
    with h5py.File(tmp_path / "episodes.hdf5", "w") as dataset:
        demo = dataset.create_group("data/demo_0")
        demo["motion/poses"] = poses
        demo["motion/seconds"] = np.arange(5) / 120
        demo["actions"] = np.zeros((2, 1))
    # Add a camera under the moving cube solely for this session. It should keep the cube centered.
    mounted_path = "/Cube/Mounted"
    overlay = Usd.Stage.CreateInMemory()
    overlay.OverridePrim("/Cube")
    UsdGeom.Camera.Define(overlay, mounted_path).AddTranslateOp().Set(Gf.Vec3d(0, 0, 4))
    cameras = {
        "offline": PlaybackCamera(eye=(3, 3, 4), target=(0, 0, 0)),
        "near": PlaybackCamera(path=near_path),
        "far": PlaybackCamera(path="/Far"),
        "mounted": PlaybackCamera(path=mounted_path),
    }

    cameras["minimal"] = PlaybackCamera(path="/Far", render_mode="minimal")
    cameras["small"] = PlaybackCamera(path="/Far", resolution=(320, 240))

    def configure_scene(usd):
        # Frame the starting position using an edit to a camera already in the recording.
        UsdGeom.XformCommonAPI(usd.GetPrimAtPath(near_path)).SetTranslate(Gf.Vec3d(-2, 0, 4))

    with RigidMotionPlayback(
        tmp_path, cameras=cameras, camera_layer=overlay.GetRootLayer(), configure_scene=configure_scene
    ) as playback:
        assert playback._products["offline"][2] != near_path
        playback.advance_to(1)
        with pytest.raises(ValueError, match="complete control step"):
            _ = playback.control_step
        first = playback.render("near", "far", "mounted")
        playback.advance_to(3)
        assert playback.render() == {}
        playback.advance_to(4)
        assert playback.render("small")["small"].shape == (240, 320, 4)
        far_only = playback.render("far")
        near_only = playback.render("near")
        assert set(far_only) == {"far"} and set(near_only) == {"near"}
        assert playback.simulation_time == 4 / 120

        # The lit cube moves out of the first camera's center and into the other camera's center.
        def has_center_cube(image):
            center = image[240:272, 368:400, :3].mean()
            backdrop = image[:32, :32, :3].mean()
            return abs(center - backdrop) > 15

        assert has_center_cube(first["mounted"]) and has_center_cube(playback.render("mounted")["mounted"])
        assert has_center_cube(first["near"]) and not has_center_cube(first["far"])
        assert has_center_cube(far_only["far"]) and not has_center_cube(near_only["near"])

        # Jump from the end to a time between samples. The cube must move back into Near's view.
        assert playback.seek(0.5 / 120) == 1
        assert playback.simulation_time == 1 / 120
        assert has_center_cube(playback.render("near")["near"])
        assert playback.seek(step=0) == 0
        assert playback.seek(seconds=4 / 120) == 4
        assert playback.control_step == 2
        assert playback.seek(step=1) == 1
        assert has_center_cube(playback.render("near")["near"])
        assert playback.seek(step=4) == 4
        assert has_center_cube(playback.render("far")["far"])
        reference = playback.render("minimal", "far")
        playback.set_render_mode("far", "minimal")
        switched = playback.render("far")["far"]
        np.testing.assert_allclose(switched, reference["minimal"], atol=1)
        assert np.abs(switched.astype(float) - reference["far"]).mean() > 1
        playback.set_render_mode("far", "rt2")
        assert has_center_cube(playback.render("far")["far"])
        assert playback.frame_index == 4
        for invalid in (-1, 1, np.nan, np.inf):
            with pytest.raises(ValueError, match="Seek time"):
                playback.seek(invalid)
        for selectors in ({}, {"seconds": 0, "step": 0}):
            with pytest.raises(TypeError, match="exactly one"):
                playback.seek(**selectors)
        for invalid_step in (-1, len(poses)):
            with pytest.raises(IndexError):
                playback.seek(step=invalid_step)
        with pytest.raises(TypeError):
            playback.seek(step=1.5)
        assert playback.frame_index == 4

        # Reframe Near onto the cube, then turn off the scene's only light while paused.
        matrix = np.eye(4)
        matrix[3, :3] = (2, 0, 4)
        playback.set_camera_transform("near", matrix)
        relit = playback.render("near")["near"]
        assert has_center_cube(relit)
        playback.set_light_intensity("/Light", 0)
        dark = playback.render("near")["near"]
        assert dark[240:272, 368:400, :3].mean() < relit[240:272, 368:400, :3].mean() - 15
        assert playback.frame_index == 4 and playback.simulation_time == 4 / 120
        playback.seek(step=1)
        playback.set_light_intensity("/Light", 1000)
        assert not has_center_cube(playback.render("near")["near"])
        playback.advance_to(4)
        assert has_center_cube(playback.render("near")["near"])
    reopened = Usd.Stage.Open(str(tmp_path / "scene.usdc"))
    assert not reopened.GetPrimAtPath(mounted_path)
    assert reopened.GetPrimAtPath(near_path).GetAttribute("xformOp:translate").Get() == Gf.Vec3d(2, 0, 4)
    assert not overlay.GetPrimAtPath("/MotionPreview")


@pytest.fixture
def cube_take(tmp_path):
    pytest.importorskip("ovstage")

    stage = Usd.Stage.CreateNew(str(tmp_path / "scene.usdc"))
    UsdGeom.Cube.Define(stage, "/Cube")
    stage.GetRootLayer().customLayerData = {
        "motionBodyPaths": Vt.StringArray(["/Cube"]),
        "controlDecimation": 2,
        "physicsDt": 0.01,
    }
    stage.GetRootLayer().Save()
    poses = np.zeros((5, 1, 7), dtype="f")
    poses[..., 6] = 1
    poses[:, 0, 0] = np.arange(5)
    with h5py.File(tmp_path / "episodes.hdf5", "w") as f:
        ep = f.create_group("data/demo_0")
        ep["motion/poses"] = poses
        ep["motion/seconds"] = np.arange(5) * 0.01
        ep["actions"] = np.zeros((2, 2))
    return poses


def test_playback_application_requirements(tmp_path, cube_take):
    """Consumers may require a subset of recorded entries, but field and action order matter."""
    from isaaclab_ov.motion_playback import RigidMotionPlayback

    descriptor = {"fields": ["position", "velocity"]}
    header = {
        "format": "isaaclab.rigid_motion",
        "version": 1,
        "poses": {"body_paths": ["/Cube"]},
        "timing": {"physics_steps_per_action": 2, "physics_dt_s": 0.01},
        "application": {"controller": "arm", "lerobot": {"names": {"action": ["lift", "tilt"]}}},
        "serialization": {"version": 1, "terms": {"record_motion": descriptor, "record_marker": None, "extra": None}},
    }

    def write_header():
        with h5py.File(tmp_path / "episodes.hdf5", "r+") as dataset:
            dataset["data"].attrs["env_args"] = json.dumps({"recording": header})

    write_header()
    configured = []
    with RigidMotionPlayback(
        tmp_path,
        expected_application_metadata={"controller": "arm"},
        expected_terms={"record_motion": descriptor, "record_marker": None},
        expected_action_names=("lift", "tilt"),
        configure_scene=configured.append,
    ) as player:
        assert player.step()
    assert len(configured) == 1

    def reject(message, **requirements):
        with pytest.raises(ValueError, match=message):
            RigidMotionPlayback(tmp_path, configure_scene=lambda _: pytest.fail("scene configured"), **requirements)

    reject("application metadata: controller", expected_application_metadata={"controller": "gripper"})
    reject("application metadata: task", expected_application_metadata={"task": None})
    reject("recording term: record_motion", expected_terms={"record_motion": {"fields": ["velocity", "position"]}})
    reject("recording term: missing", expected_terms={"missing": None})
    reject("action names or width", expected_action_names=("tilt", "lift"))
    header["application"]["lerobot"]["names"]["action"] = ["lift"]
    write_header()
    reject("action names or width", expected_action_names=("lift",))
    header["serialization"]["version"] = 2
    write_header()
    reject("Unsupported recording serialization version")
    header["serialization"] = {"version": 1}
    write_header()
    reject("missing its term table")


def test_scrub_then_load_selected_checkpoint(tmp_path, monkeypatch, cube_take):
    """Visual seeks work independently. Moving again invalidates an old read, even if already complete."""
    from isaaclab_ov.motion_playback import RigidMotionPlayback

    poses = cube_take
    with h5py.File(tmp_path / "episodes.hdf5", "r+") as f:
        ep = f["data/demo_0"]
        ep["newton/body_q"] = ep["motion/poses"]
        ep["newton/joint_q"] = np.arange(5)[:, None]
        old = f.create_group("data/demo_1")
        old["motion"] = ep["motion"]
        old["actions"] = ep["actions"]
        old["newton/body_q"] = poses + 1
    with RigidMotionPlayback(tmp_path) as player:
        frames = []
        while player.step():
            frames.append(player.frame_index)
            player.verify_current()
        assert frames == [0, 1, 2, 3, 4]
        assert not player.step() and player.frame_index == 4
        player.prefetch_checkpoint()
        player.seek(0.01)
        assert not player.checkpoint_ready
        player.verify_current()
        assert player.step() and player.frame_index == 2
        player.prefetch_checkpoint()
        rows = player.load_checkpoint()
        assert player.checkpoint_ready and player.control_step == 1
        np.testing.assert_array_equal(rows["body_q"], poses[2])
        assert rows["joint_q"][0] == 2
        assert player.step() and not player.checkpoint_ready
        assert player.load_checkpoint()["joint_q"][0] == 3
        player.seek(step=0)
        assert not player.checkpoint_ready
    with RigidMotionPlayback(tmp_path, episode="demo_1") as player:
        player.seek(step=4)

        def fail_read(*args):
            raise OSError("injected read failure")

        with monkeypatch.context() as patch:
            patch.setattr(player, "_read_checkpoint", fail_read)
            with pytest.raises(OSError, match="injected read failure"):
                player.load_checkpoint()
        np.testing.assert_array_equal(player.load_checkpoint()["body_q"], poses[4] + 1)
