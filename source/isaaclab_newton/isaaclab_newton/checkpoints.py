# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Isaac Lab checkpoint adapters for unmodified Newton's MuJoCo Warp, VBD and proxy-coupled solvers."""

import hashlib
import warnings

import newton
import numpy as np
import warp as wp
from newton import Model, NewtonDeprecationWarning
from newton.solvers import SolverMuJoCo, SolverVBD


def _check_storage(fields: dict[str, wp.array]) -> None:
    # A non-owning Warp view can declare a shape larger than its storage.
    for name, value in fields.items():
        if not isinstance(value, wp.array) or not value.is_contiguous or not value.ptr:
            raise ValueError(f"Invalid checkpoint array: {name}")
        if value.capacity < value.size * wp.types.type_size_in_bytes(value.dtype):
            raise ValueError(f"Insufficient checkpoint storage: {name}")


def _hash_numeric_fields(digest, struct) -> None:
    """Hash the sizes and numeric arrays of a MuJoCo struct, leaving out its name and path tables.

    Newton names each geom after its shape index, which shifts when a scene also loads its
    visual-only shapes, and paths point at local asset files. Neither is read by physics.
    """
    for name in sorted(dir(struct)):
        if name.startswith("_") or "name" in name or "path" in name or name == "nbuffer":
            continue
        value = getattr(struct, name)
        if isinstance(value, (np.ndarray, int, float)):
            digest.update(name.encode())
            digest.update(np.asarray(value).tobytes())


class MuJoCoWarpCheckpoint:
    """Capture solver integration state through the existing MuJoCo Warp state API.

    This adapter owns checkpoint storage, never patches a Newton class or replaces
    solver buffers. It supports awake rigid simulations with per-step input sync.
    Model parameters must remain fixed. Application clocks, controllers, sensors,
    random generators and model/runtime compatibility belong to the resume owner.
    Native overflow flags are not a substitute for per-substep capacity monitors.
    """

    engine = "newton.mujoco_warp"

    def __init__(self, solver):
        if not isinstance(solver, SolverMuJoCo) or solver.use_mujoco_cpu:
            raise NotImplementedError("This solver does not support MuJoCo Warp checkpoints.")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", NewtonDeprecationWarning)
            interval = getattr(solver, "update_data_interval", 1)
        if solver.enable_sleeping or solver.model.particle_count or interval != 1:
            raise NotImplementedError("Checkpoints require awake rigid bodies and per-step input synchronization.")
        self.solver = solver
        self.mujoco, self.mjwarp = solver.import_mujoco()
        if not all(callable(getattr(self.mjwarp, name, None)) for name in ("get_state", "set_state")):
            raise NotImplementedError("The installed MuJoCo Warp lacks integration-state capture and restore.")
        self.device = solver.device
        self.layout = (
            solver.mjw_data.nworld,
            self.mujoco.mj_stateSize(solver.mj_model, self.mujoco.mjtState.mjSTATE_INTEGRATION),
        )
        self.repeatable = solver.mjw_model.opt.deterministic == self.mjwarp.DeterminismType.ALL
        self.signature = wp.array(self._signature(), dtype=wp.uint8, device=self.device)

    def _signature(self):
        model = self.solver.mj_model
        digest = hashlib.sha256()
        for struct in (model, model.opt, model.stat):
            _hash_numeric_fields(digest, struct)
        digest.update(
            str(
                (
                    self.mujoco.__version__,
                    self.mjwarp.__version__,
                    wp.__version__,
                    self.solver.mjw_model.opt.deterministic,
                    bool(self.solver.mjw_model.opt.run_collision_detection),
                )
            ).encode()
        )
        return np.frombuffer(digest.digest(), dtype=np.uint8).copy()

    def _fields(self, state, control):
        if wp.get_device(self.device).is_capturing:
            raise RuntimeError("Checkpoint capture and restore must run outside CUDA graph capture.")
        if state is None or control is None:
            raise ValueError("Checkpointing requires state and control.")
        fields = {name: getattr(state, name) for name in ("joint_q", "joint_qd", "body_q", "body_qd", "body_f")}
        fields.update(
            {name: getattr(control, name) for name in ("joint_target_q", "joint_target_qd", "joint_f", "joint_act")}
        )
        fields["mujoco_ctrl"] = getattr(getattr(control, "mujoco", None), "ctrl", None)
        fields["overflow"] = self.solver.mjw_data.overflow
        return {name: value for name, value in fields.items() if value is not None and value.size}

    def allocate(self, state, control):
        """Allocate reusable checkpoint buffers without sampling or advancing physics."""
        out = {name: wp.empty_like(value) for name, value in self._fields(state, control).items()}
        out["integration_v1"] = wp.empty(self.layout, dtype=wp.float32, device=self.device)
        out["model_sha256"] = wp.empty_like(self.signature)
        return out

    def _validate_layout(self, fields, checkpoint):
        if checkpoint.keys() != fields.keys() | {"integration_v1", "model_sha256"}:
            raise ValueError("Incompatible checkpoint fields or version.")
        _check_storage(checkpoint)
        for name, value in checkpoint.items():
            if name == "integration_v1":
                shape, dtype = self.layout, wp.float32
            else:
                source = self.signature if name == "model_sha256" else fields[name]
                shape, dtype = source.shape, source.dtype
            if value.shape != shape or value.dtype != dtype or value.device != self.device:
                raise ValueError(f"Incompatible checkpoint array: {name}")

    def capture(self, state, control, *, out=None):
        """Return independent device arrays, reusing supplied storage only after its prior consumer finishes."""
        fields = self._fields(state, control)
        if out is None:
            out = self.allocate(state, control)
        else:
            self._validate_layout(fields, out)
        self.mjwarp.get_state(
            self.solver.mjw_model, self.solver.mjw_data, out["integration_v1"], self.mjwarp.State.INTEGRATION
        )
        for name, value in fields.items():
            wp.copy(out[name], value)
        out["model_sha256"].assign(self._signature())
        return out

    def restore(self, state, control, checkpoint):
        """Validate the complete snapshot before writing any live solver or state buffer."""
        fields = self._fields(state, control)
        self._validate_layout(fields, checkpoint)
        if not np.array_equal(checkpoint["model_sha256"].numpy(), self._signature()):
            raise ValueError("Incompatible checkpoint model or runtime.")
        if checkpoint["overflow"].numpy().any():
            raise ValueError("Cannot restore a checkpoint after solver overflow.")
        for name, value in checkpoint.items():
            if not np.isfinite(value.numpy()).all():
                raise ValueError(f"Non-finite checkpoint field: {name}")
        self.mjwarp.set_state(
            self.solver.mjw_model, self.solver.mjw_data, checkpoint["integration_v1"], self.mjwarp.State.INTEGRATION
        )
        for name, value in fields.items():
            wp.copy(value, checkpoint[name])


def _arrays(obj, prefix: str = "") -> dict[str, wp.array]:
    """Return the public arrays of a Newton State or Control, including custom attribute namespaces."""
    out = {}
    for name, value in vars(obj).items():
        if name.startswith("_"):
            continue
        if isinstance(value, wp.array):
            if value.size:
                out[prefix + name] = value
        elif isinstance(value, Model.AttributeNamespace) and not prefix:
            out.update(_arrays(value, f"{name}."))
    return out


class VBDCheckpoint:
    """Capture the state a standalone :class:`~newton.solvers.SolverVBD` carries from one step to the next.

    Particles (cloth and soft bodies) keep no solver state between steps. Rigid bodies, such as cable
    segments, also keep the previous body poses and the joint constraint multipliers that warm-start
    the next step. The adapter copies those private solver arrays in place and never patches Newton.

    External rigid integration, rigid contact history and tendons are rejected. Bind only a
    standalone solver, or a coupled entry through :class:`CoupledProxyCheckpoint`, and do not
    disable the rigid history refresh (``set_rigid_history_update(False)``) for the step after a
    restore. The particle self-contact BVH is not saved: Isaac Lab rebuilds it before every
    physics step.

    Each checkpoint carries a signature of the runtime, the main solver settings, the topology,
    joint frames, masses and particle flags at capture. Restore refuses a checkpoint whose signature
    differs from the live model, for example after pinning vertices. Other model parameters must
    stay fixed. Application clocks, controllers, sensors and random generators belong to the resume
    owner.
    """

    engine = "newton.vbd"

    _RIGID_FIELDS = (
        "body_q_prev",
        "_rigid_pose_rebaseline_mask",
        "joint_lambda_lin",
        "joint_lambda_ang",
        "joint_drive_lambda",
        "joint_limit_lambda",
        "joint_angle_prev",
        "joint_sigma_prev",
        "joint_kappa_prev",
        "joint_dkappa_prev",
    )
    """Solver arrays that a rigid step reads before overwriting (previous poses, multipliers, hinge history)."""

    def __init__(self, solver):
        if not isinstance(solver, SolverVBD):
            raise NotImplementedError("This solver does not support VBD checkpoints.")
        if solver.integrate_with_external_rigid_solver:
            raise NotImplementedError("VBD checkpoints do not support rigid bodies integrated by another solver.")
        if getattr(solver, "rigid_contact_history", False):
            raise NotImplementedError("VBD checkpoints do not support rigid contact history.")
        if solver.model.tendon_count:
            raise NotImplementedError("VBD checkpoints do not support tendons.")
        self.solver = solver
        self.device = solver.device
        self.layout = (solver.model.world_count,)
        modes = [options["deterministic"] for options in solver._module_options.values() if "deterministic" in options]
        self.repeatable = bool(modes) and all(
            mode is not None and mode != wp.DeterministicMode.NOT_GUARANTEED for mode in modes
        )
        settings = tuple(getattr(solver, name, None) for name in self._SETTINGS)
        model = solver.model
        counts = tuple(getattr(model, name) for name in self._COUNTS)
        self._fixed = hashlib.sha256(
            str((newton.__version__, wp.__version__, self.repeatable, settings, counts)).encode()
        )
        self._hash_arrays(self._fixed, self._TOPOLOGY)
        if model.shape_count:
            # A scene loads its visual-only shapes only when something draws it. VBD never collides with them.
            collides = newton.ShapeFlags.COLLIDE_SHAPES | newton.ShapeFlags.COLLIDE_PARTICLES
            self._fixed.update(model.shape_body.numpy()[model.shape_flags.numpy() & collides != 0].tobytes())

    _SETTINGS = (
        "iterations",
        "_integrates_rigid_bodies",
        "friction_epsilon",
        "particle_enable_self_contact",
        "enable_dahl_friction",
        "rigid_avbd_gamma",
        "rigid_joint_alpha",
        "rigid_contact_alpha",
        "rigid_joint_linear_ke",
        "rigid_joint_angular_ke",
        "rigid_joint_linear_kd",
        "rigid_joint_angular_kd",
    )
    _COUNTS = ("world_count", "particle_count", "body_count", "joint_count", "joint_dof_count")
    _TOPOLOGY = (
        "tri_indices",
        "edge_indices",
        "tet_indices",
        "spring_indices",
        "joint_type",
        "joint_parent",
        "joint_child",
        "joint_X_p",
        "joint_X_c",
    )
    """Model arrays hashed once: Isaac Lab does not change them after the solver is built."""
    _MASSES = ("particle_inv_mass", "particle_flags", "body_inv_mass", "body_inv_inertia")
    """Model arrays hashed at every capture and restore, since kinematic pins and randomization change them."""

    def _hash_arrays(self, digest, names):
        for name in names:
            value = getattr(self.solver.model, name, None)
            if value is not None and value.size:
                digest.update(name.encode())
                digest.update(value.numpy().tobytes())

    def _signature(self):
        digest = self._fixed.copy()
        self._hash_arrays(digest, self._MASSES)
        return np.frombuffer(digest.digest(), dtype=np.uint8).copy()

    def _solver_fields(self):
        solver = self.solver
        if not solver._integrates_rigid_bodies:
            return {}
        fields = {f"vbd.{name.lstrip('_')}": getattr(solver, name) for name in self._RIGID_FIELDS}
        if solver._has_joint_mimics:
            fields["vbd.joint_mimic_lambda"] = solver._joint_mimics.lambda_
        fields["vbd.attachment_particle_body_lambda"] = solver._attachment_particle_body_lambda
        return fields

    def _fields(self, state, control):
        if wp.get_device(self.device).is_capturing:
            raise RuntimeError("Checkpoint capture and restore must run outside CUDA graph capture.")
        if state is None or control is None:
            raise ValueError("Checkpointing requires state and control.")
        fields = {f"state.{name}": value for name, value in _arrays(state).items()}
        fields.update({f"control.{name}": value for name, value in _arrays(control).items()})
        fields.update(self._solver_fields())
        return {name: value for name, value in fields.items() if value is not None and value.size}

    def allocate(self, state, control):
        """Allocate reusable checkpoint buffers without sampling or advancing physics."""
        out = {name: wp.empty_like(value) for name, value in self._fields(state, control).items()}
        out["model_sha256"] = wp.empty(32, dtype=wp.uint8, device=self.device)
        return out

    def _validate_layout(self, fields, checkpoint):
        if checkpoint.keys() != fields.keys() | {"model_sha256"}:
            raise ValueError("Incompatible checkpoint fields or version.")
        _check_storage(checkpoint)
        for name, value in checkpoint.items():
            shape, dtype = ((32,), wp.uint8) if name == "model_sha256" else (fields[name].shape, fields[name].dtype)
            if value.shape != shape or value.dtype != dtype or value.device != self.device:
                raise ValueError(f"Incompatible checkpoint array: {name}")

    def capture(self, state, control, *, out=None):
        """Return independent device arrays, reusing supplied storage only after its prior consumer finishes."""
        fields = self._fields(state, control)
        if out is None:
            out = self.allocate(state, control)
        else:
            self._validate_layout(fields, out)
        for name, value in fields.items():
            wp.copy(out[name], value)
        out["model_sha256"].assign(self._signature())
        return out

    def restore(self, state, control, checkpoint):
        """Validate the complete snapshot before writing any live solver or state buffer."""
        fields = self._fields(state, control)
        self._validate_layout(fields, checkpoint)
        if not np.array_equal(checkpoint["model_sha256"].numpy(), self._signature()):
            raise ValueError("Incompatible checkpoint model or runtime.")
        for name, value in checkpoint.items():
            data = value.numpy()
            if data.dtype.kind == "f" and not np.isfinite(data).all():
                raise ValueError(f"Non-finite checkpoint field: {name}")
        for name, value in fields.items():
            wp.copy(value, checkpoint[name])


class CoupledProxyCheckpoint:
    """Capture a Newton proxy-coupled solver whose entries are MuJoCo Warp and VBD solvers.

    The coupled solver redistributes each entry's state from the shared state at every step, so the
    entry states are not saved. A checkpoint holds the shared state and control, each entry
    solver's carried state (the MuJoCo Warp integration state, the VBD rigid history and
    multipliers) and the lagged proxy feedback forces with their relaxation history.

    Entries stepped in place, VBD entries with particle self-contact (whose collision BVH the
    coupled step does not rebuild), proxy joint mappings, custom proxy collision pipelines, proxy
    contact matching and proxy contacts refreshed less often than every step are rejected.
    Replays are repeatable when every entry and every proxy collision pipeline runs in a
    deterministic mode and the proxy feedback uses fixed relaxation. Restore refuses a checkpoint
    from a different coupling, entry runtime or entry model signature.
    Application clocks, controllers, sensors and random generators belong to the resume owner.
    """

    engine = "newton.coupled_proxy"

    _PROXY_FIELDS = (
        "coupling_forces",
        "coupling_forces_previous",
        "proxy_qd_before",
        "aitken_residual_previous",
        "aitken_stats",
        "aitken_relaxation",
        "aitken_has_previous",
    )
    """Proxy mapping arrays carried from one coupled step to the next."""

    def __init__(self, solver):
        from newton.solvers.experimental.coupled import SolverCoupledProxy  # noqa: PLC0415

        if not isinstance(solver, SolverCoupledProxy):
            raise NotImplementedError("This solver does not support coupled-proxy checkpoints.")
        if solver._proxy_joint_mappings:
            raise NotImplementedError("Coupled-proxy checkpoints do not support proxy joint mappings.")
        for config in solver._proxy_collision_configs.values():
            if config.collide_interval != 1:
                raise NotImplementedError("Coupled-proxy checkpoints require proxy contacts refreshed every step.")
            if config.pipeline is not None and type(config.pipeline) is not newton.CollisionPipeline:
                raise NotImplementedError("Coupled-proxy checkpoints do not support custom proxy collision pipelines.")
            if config.pipeline is not None and config.pipeline.contact_matching != "disabled":
                raise NotImplementedError("Coupled-proxy checkpoints do not support proxy contact matching.")
        self.solver = solver
        self.device = solver.device
        self.layout = (solver.model.world_count,)
        self._entries = {}
        for name in solver.entry_names():
            entry = solver._entries[name]
            if entry.in_place:
                raise NotImplementedError(f"Coupled-proxy checkpoints do not support in-place entry {name!r}.")
            if isinstance(entry.solver, SolverVBD):
                if entry.solver.particle_enable_self_contact:
                    raise NotImplementedError(
                        f"Coupled-proxy checkpoints do not support particle self-contact in VBD entry {name!r}."
                    )
                self._entries[name] = VBDCheckpoint(entry.solver)
            elif isinstance(entry.solver, SolverMuJoCo):
                self._entries[name] = MuJoCoWarpCheckpoint(entry.solver)
            else:
                raise NotImplementedError(
                    f"Coupled-proxy checkpoints do not support {type(entry.solver).__name__} entry {name!r}."
                )
        mappings = (*solver._proxy_mappings, *solver._proxy_particle_mappings)
        coupling = [
            (
                m.src_name,
                m.dst_name,
                m.mode,
                m.mass_scale,
                m.proxy_relaxation,
                m.proxy_relaxation_mode,
                m.proxy_relaxation_min,
                m.proxy_relaxation_max,
            )
            for m in mappings
        ]
        # Aitken relaxation sums its residuals in thread order, as do contacts from an unordered pipeline.
        self.repeatable = (
            all(adapter.repeatable for adapter in self._entries.values())
            and all(
                config.pipeline is not None and bool(config.pipeline.deterministic)
                for config in solver._proxy_collision_configs.values()
            )
            and all(m.proxy_relaxation_mode == solver._proxy_relaxation_mode_value("fixed") for m in mappings)
        )
        entries = [(name, solver._entries[name].substeps) for name in solver.entry_names()]
        settings = (newton.__version__, wp.__version__, int(solver._coupling.iterations), coupling, entries)
        self._fixed = hashlib.sha256(str(settings).encode())
        for mapping in mappings:
            self._fixed.update(mapping.src_ids.numpy().tobytes())
            self._fixed.update(mapping.proxy_ids_global.numpy().tobytes())

    def _signature(self):
        digest = self._fixed.copy()
        for name, adapter in self._entries.items():
            digest.update(name.encode())
            signature = adapter._signature() if isinstance(adapter, VBDCheckpoint) else adapter.signature.numpy()
            digest.update(signature.tobytes())
        return np.frombuffer(digest.digest(), dtype=np.uint8).copy()

    def _fields(self, state, control):
        if wp.get_device(self.device).is_capturing:
            raise RuntimeError("Checkpoint capture and restore must run outside CUDA graph capture.")
        if state is None or control is None:
            raise ValueError("Checkpointing requires state and control.")
        fields = {f"state.{name}": value for name, value in _arrays(state).items()}
        fields.update({f"control.{name}": value for name, value in _arrays(control).items()})
        for name, adapter in self._entries.items():
            if isinstance(adapter, VBDCheckpoint):
                fields.update({f"{name}.{key}": value for key, value in adapter._solver_fields().items()})
            else:
                fields[f"{name}.overflow"] = adapter.solver.mjw_data.overflow
        mappings = {"proxy": self.solver._proxy_mappings, "particle_proxy": self.solver._proxy_particle_mappings}
        for prefix, group in mappings.items():
            for index, mapping in enumerate(group):
                for key in self._PROXY_FIELDS:
                    fields[f"{prefix}{index}.{key}"] = getattr(mapping, key)
        return {name: value for name, value in fields.items() if value is not None and value.size}

    def _layouts(self):
        """Return the shape of each MuJoCo Warp entry's integration-state snapshot."""
        return {
            f"{name}.integration_v1": adapter.layout
            for name, adapter in self._entries.items()
            if isinstance(adapter, MuJoCoWarpCheckpoint)
        }

    def allocate(self, state, control):
        """Allocate reusable checkpoint buffers without sampling or advancing physics."""
        out = {name: wp.empty_like(value) for name, value in self._fields(state, control).items()}
        for name, shape in self._layouts().items():
            out[name] = wp.empty(shape, dtype=wp.float32, device=self.device)
        out["model_sha256"] = wp.empty(32, dtype=wp.uint8, device=self.device)
        return out

    def _validate_layout(self, fields, checkpoint):
        layouts = self._layouts()
        if checkpoint.keys() != fields.keys() | layouts.keys() | {"model_sha256"}:
            raise ValueError("Incompatible checkpoint fields or version.")
        _check_storage(checkpoint)
        for name, value in checkpoint.items():
            if name == "model_sha256":
                shape, dtype = (32,), wp.uint8
            elif name in layouts:
                shape, dtype = layouts[name], wp.float32
            else:
                shape, dtype = fields[name].shape, fields[name].dtype
            if value.shape != shape or value.dtype != dtype or value.device != self.device:
                raise ValueError(f"Incompatible checkpoint array: {name}")

    def capture(self, state, control, *, out=None):
        """Return independent device arrays, reusing supplied storage only after its prior consumer finishes."""
        fields = self._fields(state, control)
        if out is None:
            out = self.allocate(state, control)
        else:
            self._validate_layout(fields, out)
        for name, adapter in self._entries.items():
            if isinstance(adapter, MuJoCoWarpCheckpoint):
                mjwarp, solver = adapter.mjwarp, adapter.solver
                mjwarp.get_state(
                    solver.mjw_model, solver.mjw_data, out[f"{name}.integration_v1"], mjwarp.State.INTEGRATION
                )
        for name, value in fields.items():
            wp.copy(out[name], value)
        out["model_sha256"].assign(self._signature())
        return out

    def restore(self, state, control, checkpoint):
        """Validate the complete snapshot before writing any live solver or state buffer."""
        fields = self._fields(state, control)
        self._validate_layout(fields, checkpoint)
        if not np.array_equal(checkpoint["model_sha256"].numpy(), self._signature()):
            raise ValueError("Incompatible checkpoint model or runtime.")
        for name, adapter in self._entries.items():
            if isinstance(adapter, MuJoCoWarpCheckpoint) and checkpoint[f"{name}.overflow"].numpy().any():
                raise ValueError("Cannot restore a checkpoint after solver overflow.")
        for name, value in checkpoint.items():
            data = value.numpy()
            if data.dtype.kind == "f" and not np.isfinite(data).all():
                raise ValueError(f"Non-finite checkpoint field: {name}")
        for name, adapter in self._entries.items():
            if isinstance(adapter, MuJoCoWarpCheckpoint):
                mjwarp, solver = adapter.mjwarp, adapter.solver
                mjwarp.set_state(
                    solver.mjw_model, solver.mjw_data, checkpoint[f"{name}.integration_v1"], mjwarp.State.INTEGRATION
                )
        for name, value in fields.items():
            wp.copy(value, checkpoint[name])


def checkpoint_adapter(solver) -> MuJoCoWarpCheckpoint | VBDCheckpoint | CoupledProxyCheckpoint:
    """Return the checkpoint adapter for a live Newton solver.

    Raises:
        NotImplementedError: If no adapter supports the solver or its configuration.
    """
    if isinstance(solver, SolverVBD):
        return VBDCheckpoint(solver)
    from newton.solvers.experimental.coupled import SolverCoupled  # noqa: PLC0415

    if isinstance(solver, SolverCoupled):
        return CoupledProxyCheckpoint(solver)
    return MuJoCoWarpCheckpoint(solver)
