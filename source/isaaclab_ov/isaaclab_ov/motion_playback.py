# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Application-controlled playback of rigid motion on an OVStage, with optional OVRTX cameras."""

from __future__ import annotations

import json
import math
import operator
from collections.abc import Callable, Mapping
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import AbstractContextManager, ExitStack, closing
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Literal

import numpy as np

if TYPE_CHECKING:
    from pxr import Sdf, Usd


PlaybackRenderMode = Literal["rt2", "minimal"]
_RENDER_MODE_TOKENS = {"rt2": "RealTimePathTracing", "minimal": "MinimalRendering"}


def _render_mode_token(mode: PlaybackRenderMode) -> str:
    try:
        return _RENDER_MODE_TOKENS[mode]
    except KeyError as exc:
        raise ValueError(f"Unknown playback render mode: {mode}") from exc


@dataclass(frozen=True)
class PlaybackCamera:
    """Select a camera from the composed playback scene, or supply a world-space eye and target."""

    path: str | None = None
    eye: tuple[float, float, float] | None = None
    target: tuple[float, float, float] | None = None
    resolution: tuple[int, int] = (768, 512)
    focal_length: float = 22.0
    render_mode: PlaybackRenderMode = "rt2"
    """OVRTX color renderer for this playback view. Minimal uses textured diffuse shading."""


def steps_at_rate(times: np.ndarray, rate: float, physics_dt: float) -> np.ndarray:
    """Choose the first recorded step at or after each output time; snap roundoff at tick boundaries."""
    if not np.isfinite(physics_dt) or physics_dt <= 0:
        raise ValueError("Expected a positive finite physics timestep")
    if np.ndim(times) != 1 or not len(times) or not np.isfinite(times).all() or np.any(np.diff(times) <= 0):
        raise ValueError("Expected finite, increasing recorded times")
    if not np.isfinite(rate) or not 0 < rate <= (1 / physics_dt) * (1 + 1e-12):
        raise ValueError(f"Output rate must be positive and no faster than the recorded steps: {rate}")
    tolerance = min(physics_dt * 1e-6, 1e-8)
    targets = np.arange(int(np.floor((times[-1] + tolerance) * rate)) + 1) / rate
    return np.searchsorted(times, targets - tolerance)


def _read_world_matrices(scene, binding, count):
    """Assemble read groups in input path order. Missing rows remain NaN and fail verification."""
    import ovstage

    result = np.full((count, 4, 4), np.nan)
    names = [scene.paths.intern_token("omni:fabric:worldMatrix")]
    with scene.stage.read_attributes(binding, names, ovstage.OrdinalRange.latest(ovstage.ORDINAL_MAX)) as read:
        for group in read.groups():
            with group:
                (column,) = group.columns
                rows = np.from_dlpack(column.dlpack(0)).reshape(-1, 4, 4)
                for i in range(group.prim_count):
                    result[group.prim_index(i)] = rows[column.data_row_index(i)]
    return result


def _expected_matrices(poses, scales):
    """Build reference USD row-vector matrices from native XYZ + XYZW poses and authored scales."""
    # Newton can publish slightly non-unit quaternions at reset. Preserve their native
    # magnitude, just as the live scene-data conversion does when rotating each basis vector.
    xyz = poses[:, 3:6].astype(np.float64)
    w = poses[:, 6].astype(np.float64)[:, None, None]
    if not np.isfinite(poses).all() or not np.allclose(np.linalg.norm(poses[:, 3:], axis=1), 1, rtol=0, atol=1e-4):
        raise ValueError("Recorded poses require finite positions and unit quaternions")
    basis = np.eye(3)
    rotated = (2 * w**2 - 1) * basis + 2 * xyz[:, :, None] * xyz[:, None, :]
    rotated += 2 * w * np.cross(xyz[:, None, :], basis)
    matrices = np.zeros((len(poses), 4, 4))
    matrices[:, :3, :3] = scales[:, :, None] * rotated
    matrices[:, 3, :3] = poses[:, :3]
    matrices[:, 3, 3] = 1
    return matrices


def _add_product(usd, scope, cfg):
    """Use an existing camera or author an offline view of the handoff."""
    from pxr import Gf, Sdf, UsdGeom, UsdRender

    if len(cfg.resolution) != 2 or any(isinstance(n, bool) or not isinstance(n, int) or n <= 0 for n in cfg.resolution):
        raise ValueError("Camera resolution requires positive integer width and height")
    if not np.isfinite(cfg.focal_length) or cfg.focal_length <= 0:
        raise ValueError("Camera focal length must be positive and finite")
    camera_path = cfg.path
    if (cfg.eye is None) != (cfg.target is None) or (camera_path is None) == (cfg.eye is None):
        raise ValueError("Provide either a captured camera path or an eye and target.")
    if cfg.eye is not None:
        camera = UsdGeom.Camera.Define(usd, scope + "/Camera")
        up = Gf.Vec3d(0, 1, 0) if UsdGeom.GetStageUpAxis(usd) == UsdGeom.Tokens.y else Gf.Vec3d(0, 0, 1)
        direction = np.asarray(cfg.target, dtype=float) - np.asarray(cfg.eye, dtype=float)
        if (
            not np.isfinite(cfg.eye).all()
            or not np.isfinite(direction).all()
            or np.linalg.norm(np.cross(direction, up)) < 1e-8
        ):
            raise ValueError("Camera eye and target must define a finite view not parallel to the scene up axis")
        view = Gf.Matrix4d().SetLookAt(Gf.Vec3d(*cfg.eye), Gf.Vec3d(*cfg.target), up)
        camera.AddTransformOp().Set(view.GetInverse())
        camera.GetFocalLengthAttr().Set(cfg.focal_length)
        camera_path = camera.GetPath()
    elif not UsdGeom.Camera.Get(usd, camera_path):
        raise ValueError(f"No USD camera at {camera_path}")
    # Playback selects captures explicitly, including cameras that had a rate or offset during collection.
    prim = usd.GetPrimAtPath(camera_path)
    for attr_name, value in (
        ("omni:sensor:frameRate", Gf.Vec2d(0, 1)),
        ("omni:sensor:startTime", Gf.Vec2d(0, 1)),
        ("omni:sensor:captureDuration", Gf.Vec2d(0, 1)),
        ("omni:sensor:frameLimit", -1),
    ):
        attr = prim.GetAttribute(attr_name)
        if attr and attr.HasAuthoredValueOpinion():
            attr.Set(value)
    product = UsdRender.Product.Define(usd, scope + "/Product")
    product.CreateCameraRel().SetTargets([camera_path])
    product.CreateResolutionAttr().Set(Gf.Vec2i(*cfg.resolution))
    color = UsdRender.Var.Define(usd, scope + "/LdrColor")
    color.CreateSourceNameAttr().Set("LdrColor")
    product.CreateOrderedVarsRel().SetTargets([color.GetPath()])
    prim = product.GetPrim()
    prim.AddAppliedSchema("OmniRtxSettingsCommonAdvancedAPI_1")
    prim.CreateAttribute("omni:rtx:rendermode", Sdf.ValueTypeNames.Token).Set(_render_mode_token(cfg.render_mode))
    prim.CreateAttribute("omni:rtx:minimal:mode", Sdf.ValueTypeNames.Int).Set(2)
    prim.CreateAttribute("omni:rtx:minimal:castShadows", Sdf.ValueTypeNames.Bool).Set(False)
    prim.CreateAttribute("omni:rtx:waitForEvents", Sdf.ValueTypeNames.TokenArray).Set(
        ["AllLoadingFinished", "OnlyOnFirstRequest"]
    )
    return str(product.GetPath()), str(color.GetPath()), str(camera_path)


def _validate_action_names(demo, parquet: bool, application, expected_action_names: tuple[str, ...]) -> None:
    if parquet:
        names = demo.inventory["native"]["features"]["action"]["names"]
    else:
        try:
            names = application["lerobot"]["names"]["action"]
        except (KeyError, TypeError):
            names = None
    if (
        names != list(expected_action_names)
        or "actions" not in demo
        or demo["actions"].shape[1:] != (len(expected_action_names),)
    ):
        raise ValueError("Incompatible recorded action names or width")


class RigidMotionPlayback(AbstractContextManager):
    """Open a recording, advance its scene, and render selected cameras at the current recorded step.

    Use as a context manager. The app owns the schedule and may pause between calls, skip ahead,
    or render several cameras together. Each returned RGBA image belongs to the caller.

    Use ``while playback.step():`` to process every recorded frame from reset through the end.
    For example, after opening with cameras named "pov" and "observer"::

        playback.advance_to(37)
        observation = playback.render("pov")["pov"]
        playback.advance_to(91)
        images = playback.render("observer", "pov")

    The file header includes the enabled recorder terms for new recordings. The selected
    episode's ``toc`` describes the datasets actually written, or is ``None`` for
    older files. Its stored byte counts exclude file overhead.

    During a drag call ``seek()`` and render as often as desired. On release call
    ``prefetch_checkpoint()`` to load one physics row in the background. Once
    ``checkpoint_ready`` is true, ``load_checkpoint()`` returns the selected arrays.
    A different seek cancels the selection. The app controls when to apply the data
    and must validate task metadata and the control boundary before resuming.

    Pass `configure_scene(stage)` to inspect the loaded USD scene and author cameras, lights,
    or background geometry into its anonymous session layer. This callback runs once before
    cameras are resolved and the OVStage backend is populated. Select authored cameras with
    `PlaybackCamera(path=...)`. Child cameras inherit their link's recorded motion.
    An optional `camera_layer` (a USD layer or filename) is composed before the callback.
    During playback, `set_camera_transform` and `set_light_intensity` update the live scene.
    A subsequent render sees the edit at the current step. Edits persist across advances and seeks.

    Use `seek(seconds=3.55)` or `seek(step=426)` to jump in either direction. The `scene` property
    exposes the populated OVStage backend if an application needs to sample another sensor itself.
    A physics adapter can read the selected row of the read-only ``episode`` while this context
    is open. Use ``frame_index`` for physics samples and ``control_step`` for completed control steps.
    The latter rejects intermediate ticks. Seeking alone only updates the visual scene.

    Before configuring the scene, playback checks each requested top-level ``expected_application_metadata``
    entry and each ``expected_terms`` descriptor for exact equality; extra recorded entries are allowed.
    A required term with descriptor None must be present with a null descriptor. ``expected_action_names``
    checks the ordered native LeRobot action labels, or the application's ``lerobot.names.action`` labels
    for HDF5. Legacy recordings need no descriptors for ordinary visual playback.
    """

    def __init__(
        self,
        directory: Path,
        *,
        episode: str = "demo_0",
        cameras: Mapping[str, PlaybackCamera] | None = None,
        camera_layer: Sdf.Layer | str | Path | None = None,
        configure_scene: Callable[[Usd.Stage], None] | None = None,
        expected_application_metadata: Mapping[str, object] | None = None,
        expected_terms: Mapping[str, dict | None] | None = None,
        expected_action_names: tuple[str, ...] | None = None,
        render_device: str = "cuda:0",
    ):
        if cameras:
            import ovrtx

            ovrtx.register_schema_paths()
        import warp as wp

        from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux

        from isaaclab.scene_data import SceneDataFormat
        from isaaclab.utils.datasets import locate_take, open_take

        from isaaclab_ov.stage import OvstageBackend, OvstageBackendCfg, bind_world_transforms

        directory, episode, parquet = locate_take(directory, episode)
        scene_path = directory / ("simulation/scene.usdc" if parquet else "scene.usdc")
        root = Sdf.Layer.FindOrOpen(str(scene_path))
        if root is None:
            raise FileNotFoundError(scene_path)
        session = Sdf.Layer.CreateAnonymous("motion-playback.usda")
        usd = Usd.Stage.Open(root, session)
        meta = usd.GetRootLayer().customLayerData
        self._paths = list(meta["motionBodyPaths"])
        self.physics_dt = meta["physicsDt"]
        if not np.isfinite(self.physics_dt) or self.physics_dt <= 0:
            raise ValueError("Recording physics timestep must be positive and finite")
        if not self._paths or len(set(self._paths)) != len(self._paths):
            raise ValueError("Recording body paths must be nonempty and unique")
        cache = UsdGeom.XformCache()
        self._scales = np.array(
            [Gf.Transform(cache.GetLocalToWorldTransform(usd.GetPrimAtPath(path))).GetScale() for path in self._paths]
        )
        self._source = SceneDataFormat.Transform()
        self._source.transforms = wp.empty(len(self._paths), dtype=wp.transformf, device="cpu")
        self._output = SceneDataFormat.TransposedMatrix44d()
        self._output.matrices = wp.empty(len(self._paths), dtype=wp.mat44d, device="cpu")
        self._mapping = wp.empty(0, dtype=wp.int32, device="cpu")
        self._body_scales = wp.array(self._scales, dtype=wp.vec3f, device="cpu")
        self.frame_index: int | None = None
        self._last_render_time = 0.0
        self._reset_render_history = False
        self._products = {}
        self._resolutions = {name: cfg.resolution for name, cfg in (cameras or {}).items()}
        with ExitStack() as stack:
            self.indexed_episode = None
            demo, header = open_take(stack, directory, episode)
            if parquet:
                self.indexed_episode = demo
                self.toc = demo.toc
            else:
                self.toc = json.loads(demo.attrs["toc"]) if "toc" in demo.attrs else None
                if "stream_manifest" in demo.attrs:
                    from episode_io.hdf5 import IndexedEpisode

                    self.indexed_episode = IndexedEpisode(demo)
            if header is not None:
                if (header["format"], header["version"]) != ("isaaclab.rigid_motion", 1):
                    raise ValueError("Unsupported rigid-motion recording format or version")
                if (
                    self._paths != header["poses"]["body_paths"]
                    or self.physics_dt != header["timing"]["physics_dt_s"]
                    or meta["controlDecimation"] != header["timing"]["physics_steps_per_action"]
                ):
                    raise ValueError("Recording header and base scene disagree on body order or timing")
            metadata = header or {}
            terms = {}
            if "serialization" in metadata:
                serialization = metadata["serialization"]
                if not isinstance(serialization, dict) or serialization.get("version") != 1:
                    raise ValueError("Unsupported recording serialization version")
                terms = serialization.get("terms")
                if not isinstance(terms, dict):
                    raise ValueError("Recording serialization is missing its term table")
            application = metadata.get("application", {})
            for name, value in (expected_application_metadata or {}).items():
                if not isinstance(application, dict) or name not in application or application[name] != value:
                    raise ValueError(f"Incompatible recording application metadata: {name}")
            for name, descriptor in (expected_terms or {}).items():
                if name not in terms or terms[name] != descriptor:
                    raise ValueError(f"Missing or incompatible recording term: {name}")
            if expected_action_names is not None:
                _validate_action_names(demo, parquet, application, expected_action_names)
            self.header = header
            self.episode = demo
            self._parquet = parquet
            self._decimation = meta["controlDecimation"]
            self._poses = demo["motion/poses"]
            self.times = demo["motion/seconds"][:]
            self.times.setflags(write=False)
            if (
                self.times.ndim != 1
                or not len(self.times)
                or self._poses.shape != (len(self.times), len(self._paths), 7)
            ):
                raise ValueError(f"Unexpected pose count or body layout: {self._poses.shape}")
            if "actions" in demo and len(self.times) != len(demo["actions"]) * self._decimation + 1:
                raise ValueError("Recorded action count disagrees with the motion timeline.")
            if not np.isfinite(self.times).all() or not np.allclose(
                self.times, np.arange(len(self._poses)) * self.physics_dt, rtol=0, atol=1e-8
            ):
                raise ValueError("Rigid-motion times must start at reset and follow the recorded physics timestep")

            if camera_layer is not None:
                overlay = (
                    camera_layer if isinstance(camera_layer, Sdf.Layer) else Sdf.Layer.FindOrOpen(str(camera_layer))
                )
                if overlay is None:
                    raise FileNotFoundError(camera_layer)
                session.subLayerPaths = [overlay.identifier]
            usd.SetEditTarget(session)
            if configure_scene is not None:
                configure_scene(usd)
            self._light_paths = {str(prim.GetPath()) for prim in usd.Traverse() if prim.HasAPI(UsdLux.LightAPI)}
            self.scene = stack.enter_context(closing(OvstageBackend(OvstageBackendCfg())))
            if cameras:
                with Usd.EditContext(usd, session):
                    preview_root = "/MotionPreview"
                    suffix = 0
                    while usd.GetPrimAtPath(preview_root):
                        suffix += 1
                        preview_root = f"/MotionPreview_{suffix}"
                    for i, (name, cfg) in enumerate(cameras.items()):
                        self._products[name] = _add_product(usd, f"{preview_root}/Sensor_{i}", cfg)
            scene_layer = usd.Flatten() if not session.empty else root
            self.scene.populate(scene_layer.ExportToString())
            self._binding = stack.enter_context(bind_world_transforms(self.scene, self._paths))
            if cameras:
                from isaaclab_ov.renderers.ovrtx_renderer import OVRTXBackend
                from isaaclab_ov.renderers.ovrtx_renderer_cfg import OVRTXBackendCfg

                self.scene.commit()
                cfg = OVRTXBackendCfg(use_ovstage=True, read_gpu_transforms=False, device=render_device)
                backend = stack.enter_context(closing(OVRTXBackend(cfg)))
                self._renderer = backend.renderer
                self._renderer.attach_ovstage(self.scene.stage)
            # Threads start only when the application requests physics. Join before closing the recording.
            self._reader = stack.enter_context(
                ThreadPoolExecutor(max_workers=1, thread_name_prefix="checkpoint-reader")
            )
            self._checkpoint: Future[dict[str, np.ndarray]] | None = None
            self._resources = stack.pop_all()

    def __exit__(self, *exc):
        self._invalidate_checkpoint()
        self._resources.close()

    @property
    def simulation_time(self) -> float:
        """Simulation time of the published frame in seconds relative to reset."""
        if self.frame_index is None:
            raise RuntimeError("Advance to a recorded step first.")
        return float(self.times[self.frame_index])

    def seek(self, seconds: float | None = None, *, step: int | None = None) -> int:
        """Jump in either direction by simulation time or zero-based recorded step. Return the selected index.

        Only reads visual poses. Call prefetch_checkpoint() on release if physics is needed.
        Supply exactly one of seconds or step. A positional argument is seconds relative to reset.
        Time selects the first step at or after the request, with up to 10 ns tolerance for roundoff.
        """
        if seconds is not None and step is None:
            tolerance = min(self.physics_dt * 1e-6, 1e-8)
            if not math.isfinite(seconds) or not self.times[0] - tolerance <= seconds <= self.times[-1] + tolerance:
                raise ValueError(f"Seek time {seconds} is outside [{self.times[0]}, {self.times[-1]}] seconds")
            step = min(int(self.times.searchsorted(seconds - tolerance)), len(self.times) - 1)
        elif step is not None and seconds is None:
            step = self._checked_step(step)
        else:
            raise TypeError("Supply exactly one of seconds or step.")
        if step != self.frame_index:
            self._publish_frame(step)
            # A seek is a discontinuity even when it jumps forward past unseen motion.
            self._reset_render_history = True
        return step

    def _invalidate_checkpoint(self) -> None:
        if self._checkpoint is not None:
            self._checkpoint.cancel()
            self._checkpoint = None

    def prefetch_checkpoint(self) -> None:
        """On scrub release, start reading the selected Newton row without stepping or changing the scene.

        Seeking elsewhere detaches any in-flight result. Repeated requests for the same frame
        share a single read. The worker only loads CPU data and never modifies live physics.
        """
        if self.frame_index is None:
            raise RuntimeError("Select a recorded frame before requesting a checkpoint.")
        if self._checkpoint is None:
            self._checkpoint = self._reader.submit(self._read_checkpoint, self.frame_index, self._current_pose)

    def _read_checkpoint(self, step: int, pose: np.ndarray) -> dict[str, np.ndarray]:
        if "newton" not in self.episode:
            raise ValueError("This recording has no Newton checkpoints.")
        fields = self.episode["newton"]
        rows = {}
        for name, dataset in fields.items():
            if len(dataset) != len(self.times):
                raise ValueError(f"Checkpoint field {name} is not aligned with motion.")
            if self.indexed_episode is not None:
                field = f"newton/{name}"
                if self.indexed_episode.row(field, step=step) != step:
                    raise ValueError(f"Misaligned checkpoint index for {field}")
            # A LeRobot take may store poses once for both uses; the visual seek already read this row.
            shared = self._parquet and dataset is self._poses
            rows[name] = pose if name == "body_q" and shared else dataset[step]
        return rows

    @property
    def checkpoint_ready(self) -> bool:
        """Whether the current request has finished. load_checkpoint() propagates read errors."""
        return self._checkpoint is not None and self._checkpoint.done()

    def load_checkpoint(self) -> dict[str, np.ndarray]:
        """Get the current frame's Newton arrays, waiting only if needed. Treat the arrays as borrowed."""
        self.prefetch_checkpoint()
        request = self._checkpoint
        try:
            return request.result()
        except Exception:
            if self._checkpoint is request:
                self._checkpoint = None
            raise

    @property
    def control_step(self) -> int:
        """Completed actions at this frame. Physics resumption requires a control boundary."""
        if self.frame_index is None or self.frame_index % self._decimation:
            raise ValueError("Seek to a complete control step before resuming physics")
        return self.frame_index // self._decimation

    def step(self) -> bool:
        """Publish the next recorded frame without rendering or advancing physics.

        The first call selects frame zero. After a seek, continue from the selected frame.
        Return False at the end and leave the final frame available for rendering or resume.
        """
        index = 0 if self.frame_index is None else self.frame_index + 1
        if index >= len(self.times):
            return False
        self.advance_to(index)
        return True

    def advance_to(self, step: int) -> None:
        """Publish one recorded pose frame. Skipping forward incurs one stage write and zero renders."""
        step = self._checked_step(step)
        if self.frame_index is not None and step < self.frame_index:
            raise ValueError("Playback can only advance forward.")
        if step != self.frame_index:
            self._publish_frame(step)

    def _checked_step(self, step: int) -> int:
        step = operator.index(step)
        if not 0 <= step < len(self.times):
            raise IndexError(f"Recorded step {step} is outside [0, {len(self.times)})")
        return step

    def _publish_frame(self, step: int) -> None:
        self._publish_poses(step, self._poses[step])

    def _publish_poses(self, step: int, frame: np.ndarray) -> None:
        """Commit world poses in recording body order at a tick on the playback timeline."""
        import warp as wp

        from isaaclab.scene_data.scene_data_provider import ConversionKernels

        from isaaclab_ov.stage import write_world_transforms

        if not np.isfinite(frame).all():
            raise ValueError(f"Non-finite pose at step {step}")
        self._source.transforms.assign(frame)
        wp.launch(
            ConversionKernels.convert_Transform_to_TransposedMatrix44d,
            dim=len(self._paths),
            inputs=[self._source, self._mapping, self._body_scales],
            outputs=[self._output],
            device="cpu",
        )
        write_world_transforms(self.scene, self._binding, self._output.matrices)
        self._ordinal = self.scene.commit()
        self._invalidate_checkpoint()
        self._current_pose = frame
        self.frame_index = step

    def verify_current(self) -> float:
        """Check every body's derived world matrix against the source pose and return the maximum error."""
        if self.frame_index is None:
            raise RuntimeError("Advance to a recorded step first.")
        actual = _read_world_matrices(self.scene, self._binding, len(self._paths))
        reference = _expected_matrices(self._poses[self.frame_index], self._scales)
        if not np.allclose(actual, reference, rtol=0, atol=2e-5):
            raise RuntimeError(f"Rendered body transforms disagree with recorded poses at step {self.frame_index}")
        return float(np.max(np.abs(actual - reference)))

    def set_camera_transform(self, name: str, local_transform: np.ndarray) -> None:
        """Set a named camera's parent-relative USD matrix (row vectors, translation in the last row)."""
        import ovstage

        from isaaclab_ov.stage import xform_tensor_from_numpy

        camera_path = self._products[name][2]
        matrix = np.asarray(local_transform, dtype=np.float64)
        if (
            matrix.shape != (4, 4)
            or not np.isfinite(matrix).all()
            or not np.allclose(matrix[:, 3], [0, 0, 0, 1], rtol=0, atol=1e-8)
        ):
            raise ValueError("Expected a finite affine 4x4 USD camera transform.")
        with self.scene.query([camera_path]) as query:
            self.scene.stage.write_attribute(
                query,
                "omni:xform",
                ordinal=self.scene.ordinal,
                tensors=xform_tensor_from_numpy(matrix[None]),
                is_array=False,
                semantic=ovstage.AttributeSemantic.MATRIX,
            ).wait()
        self._commit_scene_edit()

    def set_light_intensity(self, path: str, intensity: float) -> None:
        """Set the USD intensity of a playback light without changing the recorded time."""
        if path not in self._light_paths:
            raise ValueError(f"No USD light at {path}")
        if not 0 <= intensity <= float(np.finfo(np.float32).max):
            raise ValueError("Expected a finite, nonnegative float32 light intensity.")
        with self.scene.query([path]) as query:
            self.scene.stage.write_attribute(
                query,
                "inputs:intensity",
                ordinal=self.scene.ordinal,
                tensors=np.array([intensity], dtype=np.float32),
                is_array=False,
            ).wait()
        self._commit_scene_edit()

    def _commit_scene_edit(self) -> None:
        self._ordinal = self.scene.commit()
        self._reset_render_history = True

    def set_render_mode(self, name: str, mode: PlaybackRenderMode) -> None:
        """Switch this named render product between RT2 and RTX Minimal at the current step."""
        import ovstage

        product_path = self._products[name][0]
        token = self.scene.paths.intern_token(_render_mode_token(mode))
        with self.scene.query([product_path]) as query:
            self.scene.stage.write_attribute(
                query,
                "omni:rtx:rendermode",
                ordinal=self.scene.ordinal,
                tensors=np.array([token.raw_id], dtype=np.uint64),
                is_array=False,
                semantic=ovstage.AttributeSemantic.TOKEN_ID,
            ).wait()
        self._commit_scene_edit()

    def render(self, *camera_names: str) -> dict[str, np.ndarray]:
        """Render only the named cameras together at the current committed step."""
        if not camera_names:
            return {}
        time = self.simulation_time
        products = {name: self._products[name] for name in camera_names}
        from ovrtx import Device

        if self._reset_render_history:
            self._renderer.reset(time=time)
            self._last_render_time = time
        # A failed native step may have advanced the renderer clock.
        self._reset_render_history = True
        outputs = self._renderer.step(
            render_products={path for path, _, _ in products.values()},
            delta_time=time - self._last_render_time,
            ordinal=self._ordinal,
        )
        if not math.isclose(outputs.simulation_end_time, time, rel_tol=0, abs_tol=1e-8):
            raise RuntimeError(f"Renderer clock {outputs.simulation_end_time} disagrees with recorded time {time}")
        self._last_render_time = time
        images = {}
        for name, (product, color, _) in products.items():
            if product not in outputs or len(outputs[product].frames) != 1:
                raise RuntimeError(f"Expected one frame from {name} at recorded step {self.frame_index}")
            frame = outputs[product].frames[0]
            mapping = frame.render_vars[color].map(device=Device.CPU)
            try:
                mapping.wait()
                pixels = np.from_dlpack(mapping)
                width, height = self._resolutions[name]
                if pixels.dtype != np.uint8 or pixels.size != width * height * 4:
                    raise ValueError(f"Unexpected LdrColor image: {pixels.shape} {pixels.dtype}")
                images[name] = pixels.reshape(height, width, 4).copy()
            finally:
                mapping.unmap()
        self._reset_render_history = False
        return images
