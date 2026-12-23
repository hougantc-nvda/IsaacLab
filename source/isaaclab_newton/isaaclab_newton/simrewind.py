# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Newton MuJoCo-Warp, VBD and proxy-coupled binding. The supplied adapter owns all physics serialization."""

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING

import numpy as np
import torch
import warp as wp
from newton import Control, Model, State

from isaaclab.simrewind import Backend, Capabilities

from .checkpoints import (
    CoupledProxyCheckpoint,
    MuJoCoWarpCheckpoint,
    VBDCheckpoint,
    _check_storage,
    checkpoint_adapter,
)

if TYPE_CHECKING:
    from .physics import NewtonManager

__all__ = ["NewtonRewindBackend"]

Fields = dict[str, wp.array]


@wp.kernel
def _gather(
    src: wp.array2d(dtype=wp.int32),
    dst: wp.array2d(dtype=wp.int32),
    src_ids: wp.array(dtype=int),
    dst_ids: wp.array(dtype=int),
):
    i, j = wp.tid()
    dst[dst_ids[i], j] = src[src_ids[i], j]


@wp.kernel
def _check_metadata(
    signature: wp.array(dtype=wp.uint8),
    expected: wp.array(dtype=wp.uint8),
    overflow: wp.array(dtype=wp.int32),
    invalid: wp.array(dtype=int),
):
    i = wp.tid()
    if i < expected.shape[0] and signature[i] != expected[i]:
        wp.atomic_max(invalid, 0, 1)
    if i < overflow.shape[0] and overflow[i] != 0:
        wp.atomic_max(invalid, 1, 1)


@wp.kernel
def _check_finite(values: wp.array(dtype=float), invalid: wp.array(dtype=int)):
    i = wp.tid()
    if not wp.isfinite(values[i]):
        wp.atomic_max(invalid, 2, 1)


def _words(value: wp.array, worlds: int) -> wp.array:
    # Newton flattens vectors and transforms. Ignore any allocator padding at the end.
    size = value.size * wp.types.type_size_in_bytes(value.dtype)
    if value.size % worlds or size % (4 * worlds):
        raise ValueError("Checkpoint field has no contiguous, uniform world layout")
    return wp.array(ptr=value.ptr, dtype=wp.int32, shape=(worlds, size // (4 * worlds)), device=value.device)


def _check_replication(model: Model, worlds: int) -> None:
    if worlds != model.world_count:
        raise ValueError("Expected one independent MuJoCo-Warp world per Newton world")
    for name in ("body_world_start", "joint_coord_world_start", "joint_dof_world_start"):
        offsets = getattr(model, name).numpy()
        # The extra sentinel counts global objects following the last world.
        if (
            offsets.shape != (worlds + 2,)
            or offsets[0] != 0
            or offsets[-1] != offsets[-2]
            or np.any(np.diff(offsets[:-1]) != offsets[1])
        ):
            raise ValueError(f"World fan-out requires identical local layouts without global state ({name})")


class NewtonRewindBackend(Backend[Fields]):
    """Bind an existing MuJoCoWarpCheckpoint, VBDCheckpoint or CoupledProxyCheckpoint, live Newton state and control.

    Opt in to fan-out only for identical physics parameters and coincident world frames.
    The Newton layout check cannot detect arbitrary per-world parameter overrides.
    Fan-out requires the MuJoCo Warp adapter.
    Keep the bound buffers stable and create a new session if the solver is rebuilt.
    """

    def __init__(
        self,
        adapter: MuJoCoWarpCheckpoint | VBDCheckpoint | CoupledProxyCheckpoint,
        state: State,
        control: Control,
        *,
        replicated_worlds: bool = False,
    ):
        self._adapter = adapter
        self._state = state
        self._control = control
        self._scratch = None
        worlds = adapter.layout[0]
        fanout = replicated_worlds and worlds > 1
        if fanout:
            if not isinstance(adapter, MuJoCoWarpCheckpoint):
                raise ValueError(f"{adapter.engine} does not support world fan-out")
            _check_replication(adapter.solver.model, worlds)
        self._capabilities = Capabilities(adapter.engine, worlds, adapter.repeatable, fanout)
        self._manager = None

    @classmethod
    def from_manager(cls, manager: "NewtonManager", *, replicated_worlds: bool = False) -> "NewtonRewindBackend":
        """Bind the live solver, state and control of Isaac Lab's Newton physics manager.

        A restore through this binding also publishes the restored state to asset data and renderers.
        Bind again when the manager's backend builds a new solver.

        Raises:
            NotImplementedError: If the live physics cannot be checkpointed; see :attr:`unsupported`.
        """
        backend = manager.backend
        self = cls(
            checkpoint_adapter(backend.solver), backend.state_0, backend.control, replicated_worlds=replicated_worlds
        )
        self._manager = manager
        if self.unsupported:
            raise NotImplementedError(self.unsupported)
        return self

    @property
    def capabilities(self) -> Capabilities:
        """Return the solver mode and whether world remapping was enabled."""
        return self._capabilities

    @property
    def solver(self):
        """The Newton solver this binding checkpoints."""
        return self._adapter.solver

    @property
    def unsupported(self) -> str:
        """Why the bound physics cannot be checkpointed now, or an empty string when it can."""
        if self._manager is not None and self._manager.backend.actuators is not None:
            # Their delay and supply state lives outside the solver and the checkpoint.
            return "Newton checkpoints do not capture the state of Newton actuators."
        return ""

    def capture(self, out: Fields | None = None) -> Fields:
        """Snapshot the bound state, controls and the solver state the adapter covers.

        Args:
            out: Storage of an earlier capture to overwrite. Allocated when None.
        """
        if self.unsupported:
            raise NotImplementedError(self.unsupported)
        with wp.ScopedDevice(self._adapter.device):
            return self._adapter.capture(self._state, self._control, out=out)

    def restore(self, saved: Fields) -> None:
        """Restore in place on the solver device, preserving the caller's current device."""
        if self.unsupported:
            raise NotImplementedError(self.unsupported)
        with wp.ScopedDevice(self._adapter.device):
            self._adapter.restore(self._state, self._control, saved)
        if self._manager is not None:
            self._manager.notify_state_restored()

    def from_rows(self, rows: Mapping, out: Fields | None = None) -> Fields:
        """Copy one recorded row of every field into device checkpoint storage for the bound solver.

        Args:
            rows: One host row per recorded field, as an HDF5 or LeRobot take stores it.
            out: Storage of an earlier capture to overwrite. Allocated when None.

        Returns:
            The device checkpoint, which :meth:`restore` still validates.

        Raises:
            ValueError: If the fields, shapes or data types differ from the bound solver's checkpoint.
        """
        with wp.ScopedDevice(self._adapter.device):
            if out is None:
                out = self._adapter.allocate(self._state, self._control)
            if set(rows) != set(out):
                raise ValueError("Incompatible Newton checkpoint schema.")
            for name, array in out.items():
                dst = wp.to_torch(array)
                src = torch.as_tensor(rows[name])
                if dst.shape != src.shape or dst.dtype != src.dtype:
                    raise ValueError(f"Incompatible Newton checkpoint field {name}")
                dst.copy_(src)
        return out

    def _validate_sources(self, sources, template: Fields) -> None:
        # Validate whole parents, including any discarded worlds. A valid last parent
        # must never mask an earlier incompatible signature or a failed simulation.
        device = self._adapter.device
        signature = self._adapter.signature
        invalid = wp.zeros(3, dtype=int, device=device)
        for saved, _, _ in sources:
            if saved.keys() != template.keys():
                raise ValueError("Incompatible checkpoint fields")
            _check_storage(saved)
            for name, ref in template.items():
                value = saved[name]
                if value.shape != ref.shape or value.dtype != ref.dtype or value.device != device:
                    raise ValueError(f"Incompatible checkpoint array: {name}")
            wp.launch(
                _check_metadata,
                dim=max(signature.size, saved["overflow"].size),
                inputs=[saved["model_sha256"], signature, saved["overflow"], invalid],
                device=device,
            )
            for name, value in saved.items():
                if name in ("model_sha256", "overflow"):
                    continue
                if value.dtype not in (wp.float32, wp.transform, wp.spatial_vector):
                    raise ValueError(f"Unsupported Newton fan-out dtype for {name}")
                rows = _words(value, self.capabilities.worlds)
                floats = wp.array(ptr=value.ptr, dtype=wp.float32, shape=(rows.size,), device=device)
                wp.launch(_check_finite, dim=rows.size, inputs=[floats, invalid], device=device)
        bad_signature, overflow, nonfinite = invalid.numpy()
        if bad_signature:
            raise ValueError("Incompatible checkpoint model or runtime")
        if overflow:
            raise ValueError("Cannot branch after solver overflow")
        if nonfinite:
            raise ValueError("Non-finite checkpoint field in fan-out source")

    def restore_worlds(self, sources: Sequence[tuple[Fields, int]]) -> None:
        """Gather complete world rows into reusable device storage, then restore the batch."""
        if not self.capabilities.fanout:
            super().restore_worlds(sources)
            return
        device = self._adapter.device
        if wp.get_device(device).is_capturing:
            raise RuntimeError("Restore must run outside CUDA graph capture")
        worlds = self.capabilities.worlds
        sources = tuple(sources)
        if len(sources) != worlds:
            raise ValueError("Expected one source per destination world")
        groups = {}
        for dst, (saved, row) in enumerate(sources):
            if type(row) is not int or not 0 <= row < worlds:
                raise ValueError("Invalid source world")
            _, src_ids, dst_ids = groups.setdefault(id(saved), (saved, [], []))
            src_ids.append(row)
            dst_ids.append(dst)
        if self._scratch is None:
            self._scratch = self._adapter.allocate(self._state, self._control)
        out = self._scratch
        self._validate_sources(groups.values(), out)
        wp.copy(out["model_sha256"], self._adapter.signature)
        for saved, src_ids, dst_ids in groups.values():
            src = wp.array(src_ids, dtype=wp.int32, device=device)
            dst = wp.array(dst_ids, dtype=wp.int32, device=device)
            for name, value in saved.items():
                if name == "model_sha256":
                    continue
                data = _words(value, worlds)
                wp.launch(
                    _gather,
                    dim=(len(src_ids), data.shape[1]),
                    inputs=[data, _words(out[name], worlds), src, dst],
                    device=device,
                )
        # The pinned adapter performs its original validation against the live model.
        self.restore(out)
