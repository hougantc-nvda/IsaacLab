# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Record a single Newton environment's rigid-body motion for offline OVStage playback."""

from datetime import UTC, datetime
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import torch
import warp as wp

from pxr import Sdf, Usd, UsdGeom, Vt

from isaaclab.envs.mdp.recorders.recorders_cfg import PreStepActionsRecorderCfg
from isaaclab.managers.recorder_manager import RecorderManagerBaseCfg, RecorderTerm, RecorderTermCfg
from isaaclab.scene_data import SceneDataFormat
from isaaclab.utils import configclass
from isaaclab.utils.datasets.hdf5_dataset_file_handler import HDF5DatasetFileHandler, longest_field_length
from isaaclab.utils.datasets.streaming import StreamingDatasetWriter
from isaaclab.utils.datasets.streaming_hdf5 import StreamingHDF5DatasetFileHandler

from isaaclab_ov.stage import export_stage_to_string


class MotionFile(HDF5DatasetFileHandler):
    """Reserve new motion output and write an explicit tensor inventory."""

    create_mode = "x"
    write_toc = True

    def create(self, file_path, env_name=None):
        Path(file_path).parent.mkdir(parents=True, exist_ok=False)
        super().create(file_path, env_name)

    def _episode_sample_count(self, group) -> int:
        """Count control samples, or the longest field of a motion-only episode."""
        return len(group["actions"]) if "actions" in group else longest_field_length(group)


class MotionStream(StreamingHDF5DatasetFileHandler):
    """Stream motion with an explicit per-episode tensor inventory."""

    write_toc = True

    def create(self, file_path, env_name=None):
        Path(file_path).parent.mkdir(parents=True, exist_ok=False)
        super().create(file_path, env_name)


class RigidMotionRecorder(RecorderTerm):
    """Capture the initial frame and every completed Lab physics tick in native XYZ + XYZW format."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        if not cfg.scene_file:
            raise ValueError("Rigid motion recording requires scene_file.")
        if self._env.num_envs != 1:
            raise ValueError("Rigid motion recording currently supports one environment.")
        self.paths = None

    def recording_descriptor(self) -> dict:
        return {
            "stream": "motion",
            "cadence": "reset_and_every_physics_tick",
            "fields": [
                {"name": "poses", "shape": [len(self.provider.backend.transform_paths), 7], "dtype": "float32"},
                {"name": "seconds", "shape": [], "dtype": "float64"},
            ],
        }

    def record_post_reset(self, env_ids):
        self.provider = self._env.sim.get_scene_data_provider()
        paths = tuple(self.provider.backend.transform_paths)
        if not paths or len(paths) != len(set(paths)):
            raise ValueError("Newton must publish a nonempty, unique ordered body-path table.")
        if self.paths is not None and self.paths != paths:
            raise ValueError("Body layout changed between episodes.")
        if self.paths is None:
            _save_scene(self._env, paths, self.cfg.scene_file)
            stage = self._env.scene.stage
            header = {
                "format": "isaaclab.rigid_motion",
                "version": 1,
                "created_utc": datetime.now(UTC).isoformat(),
                "scene": Path(self.cfg.scene_file).name,
                "task": getattr(self._env.cfg, "env_name", None),
                "software": _software_versions(),
                "timing": {
                    "clock": "simulation",
                    "unit": "seconds",
                    "origin": "episode reset",
                    "frame_zero": "post-reset state",
                    "sampling": "after every physics step",
                    "physics_dt_s": self._env.physics_dt,
                    "physics_steps_per_action": self._env.cfg.decimation,
                },
                "poses": {
                    "frame": "world",
                    "translation_unit": "meters",
                    "components": ["x", "y", "z", "qx", "qy", "qz", "qw"],
                    "up_axis": str(UsdGeom.GetStageUpAxis(stage)),
                    "scene_meters_per_unit": UsdGeom.GetStageMetersPerUnit(stage),
                    "body_paths": paths,
                },
                "configuration": {
                    "terms": list(self._env.recorder_manager.active_terms),
                    "stream_recorder": _describe_stream_recorder(
                        self._env.recorder_manager.cfg.stream_recorder_factory
                    ),
                    "async_write": issubclass(
                        self._env.recorder_manager.cfg.dataset_file_handler_class_type, StreamingDatasetWriter
                    ),
                    "compression": self._env.recorder_manager.cfg.dataset_compression,
                },
                "serialization": {
                    "version": 1,
                    "terms": {
                        name: self._env.recorder_manager.get_term(name).recording_descriptor()
                        for name in self._env.recorder_manager.active_terms
                    },
                },
                "application": self.cfg.application_metadata,
            }
            self._env.recorder_manager.set_recording_metadata(header)
            self.paths = paths
        self.start_time = self._env.sim.backend_manager.get_simulation_time()
        return self._sample()

    def record_post_physics_decimation_step(self):
        return self._sample()

    def _sample(self):
        source = SceneDataFormat.Transform()
        if not self.provider.get_transforms(source):
            raise RuntimeError("Physics did not publish rigid poses.")
        poses = wp.to_torch(source.transforms).unsqueeze(0)
        seconds = self._env.sim.backend_manager.get_simulation_time() - self.start_time
        return "motion", {"poses": poses, "seconds": torch.tensor([seconds], dtype=torch.float64)}


def _describe_stream_recorder(factory) -> dict | None:
    """Name the configured timed recorder and, where it exposes them, its sample adapter and policy fields."""
    if factory is None:
        return None
    adapter = getattr(factory, "adapter_factory", None)
    return {
        "factory": getattr(factory, "__name__", type(factory).__name__),
        "adapter": getattr(adapter, "__name__", None),
        "policy_fields": list(getattr(factory, "policy_fields", ())),
    }


def _require_episode_io():
    """Import the optional timed-recording package, naming the install step when it is missing."""
    try:
        import episode_io
    except ModuleNotFoundError as exc:
        if exc.name != "episode_io":
            raise
        raise ModuleNotFoundError(
            "Indexed and LeRobot motion recording need the optional episode_io package."
            " From the Isaac Lab root, run: uv pip install -e 'tools/episode_io[hdf5]'"
            " (add the lerobot or ovannotators extra as needed).",
            name="episode_io",
        ) from exc
    return episode_io


def _software_versions():
    versions = {}
    for name in ("isaaclab", "newton", "ovstage", "warp-lang"):
        try:
            versions[name] = version(name)
        except PackageNotFoundError:
            versions[name] = None
    return versions


def _save_scene(env, paths, filename):
    # The visual export keeps the loaded scene and material composition, without re-importing a physics model.
    usda = export_stage_to_string(env.scene.stage, [], (), env_paths=env.scene.env_prim_paths)
    layer = Sdf.Layer.CreateAnonymous()
    if not layer.ImportFromString(usda):
        raise ValueError("Could not read the prepared visual scene.")
    stage = Usd.Stage.Open(layer)
    missing = [path for path in paths if not stage.GetPrimAtPath(path).IsA(UsdGeom.Xformable)]
    if missing:
        raise ValueError(f"Published bodies without visual transform prims: {missing}")
    layer.customLayerData = {
        **layer.customLayerData,
        "motionBodyPaths": Vt.StringArray(paths),
        "physicsDt": env.physics_dt,
        "controlDecimation": env.cfg.decimation,
    }
    if not layer.Export(str(filename)):
        raise OSError(f"Could not export {filename}")


@configclass
class RigidMotionRecorderCfg(RecorderTermCfg):
    class_type: type = RigidMotionRecorder
    scene_file: str = ""
    application_metadata: dict = {}


@configclass
class MotionRecordingCfg(RecorderManagerBaseCfg):
    record_actions = PreStepActionsRecorderCfg()
    record_motion = RigidMotionRecorderCfg()
    export_in_record_pre_reset = True
    export_in_close = True


def motion_recording_cfg(
    directory: Path,
    *,
    application_metadata: dict | None = None,
    cfg_type: type[MotionRecordingCfg] = MotionRecordingCfg,
    async_write: bool = True,
    enabled_terms: tuple[str, ...] | None = None,
    stream_adapter: type | None = None,
    storage: str = "hdf5",
) -> MotionRecordingCfg:
    """Configure single-world recording without creating output or starting I/O.

    Specify the names of the Isaac Lab recorder terms to instantiate in ``enabled_terms``.
    Use storage="lerobot" with paired actions and observation.state terms for a session of standard v3 takes.
    A stream adapter such as episode_io.ovannotators.OvannotatorsAdapter indexes fields by source step and time.
    Omit enabled_terms to use all terms on ``cfg_type``. For poses alone, pass ``("record_motion",)``.
    By default a background HDF5 writer drains a block every 100 physics steps. Call
    ``export_episodes()`` to publish the completed episode. Pass ``async_write=False``
    for the original in-memory recorder and any custom file handler configured by the task.

    The returned configuration exports on every environment reset and on close, so no episode
    is dropped. That export runs on the simulation thread. An HDF5 export is a cheap rename
    inside the file; a LeRobot export re-encodes the whole take and syncs it to disk, which
    can stall the simulation for seconds on long takes. To choose the moment yourself, set
    ``export_in_record_pre_reset = False`` on the result and call ``export_episodes()``.
    """
    cfg = cfg_type(dataset_export_dir_path=str(directory), dataset_filename="episodes")
    if enabled_terms is not None:
        available = {key for key, value in vars(cfg).items() if isinstance(value, RecorderTermCfg)}
        selected = set(enabled_terms)
        if selected - available:
            raise ValueError(f"Unknown recording terms: {sorted(selected - available)}. Available: {sorted(available)}")
        if "record_motion" not in selected:
            raise ValueError("Rigid motion playback requires record_motion.")
        for key in available - selected:
            setattr(cfg, key, None)
    if stream_adapter is not None and not async_write:
        raise ValueError("A stream adapter requires async_write=True.")
    if storage not in ("hdf5", "lerobot"):
        raise ValueError(f"Unknown motion storage: {storage}")
    if storage == "lerobot" and not async_write:
        raise ValueError("LeRobot requires asynchronous writing.")
    if stream_adapter is not None or storage == "lerobot":
        episode_io = _require_episode_io()
        cfg.stream_recorder_factory = episode_io.RecorderFactory(
            stream_adapter or episode_io.NumpyAdapter, policy_fields=("actions",)
        )
    if storage == "lerobot":
        from .lerobot_stream import LeRobotMotionStream

        cfg.dataset_file_handler_class_type = LeRobotMotionStream
        directory = directory / "simulation"
    elif async_write:
        cfg.dataset_file_handler_class_type = MotionStream
    elif cfg.dataset_file_handler_class_type is HDF5DatasetFileHandler:
        cfg.dataset_file_handler_class_type = MotionFile
    cfg.record_motion.scene_file = str(directory / "scene.usdc")
    cfg.record_motion.application_metadata = application_metadata or {}
    return cfg
