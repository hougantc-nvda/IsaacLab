# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Opt-in Newton physics checkpoints for Isaac Lab's recorder manager."""

from __future__ import annotations

import torch
import warp as wp

from isaaclab.managers.recorder_manager import RecorderTerm

from .simrewind import NewtonRewindBackend


class NewtonCheckpointRecorder(RecorderTerm):
    """Record reset and post-physics checkpoints for one Newton environment.

    Add a ``RecorderTermCfg(class_type=NewtonCheckpointRecorder)`` alongside the action
    and motion terms. Row zero is reset. Each later row represents a completed physics
    tick. Restore application clocks, controllers and sensors separately before taking
    the next action. MuJoCo Warp, standalone VBD and proxy-coupled MuJoCo Warp and VBD
    solvers are supported. Newton actuators are rejected because their state is not
    checkpointed.
    """

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self._scratch = None
        self._rewind = None
        # Reject an unsupported solver before recording starts. A solver that does not exist
        # yet, as when the simulation starts later, is validated on the first sample instead.
        backend = self._manager().backend
        if backend is not None and backend.solver is not None:
            self._bind()

    def record_post_reset(self, env_ids):
        self._scratch = None
        return self.record_post_physics_decimation_step()

    def _manager(self):
        if self._env.num_envs != 1:
            raise ValueError("Newton checkpoints require a single environment.")
        return self._env.sim.backend_manager

    def _bind(self) -> NewtonRewindBackend:
        """Return the binding of the live solver. The backend builds a new solver when it restarts."""
        manager = self._manager()
        if self._rewind is None or self._rewind.solver is not manager.backend.solver:
            self._rewind = NewtonRewindBackend.from_manager(manager)
            self._scratch = None
        return self._rewind

    def _checkpoint_fields(self):
        self._scratch = self._bind().capture(out=self._scratch)
        return {name: wp.to_torch(buf) for name, buf in self._scratch.items()}

    def recording_descriptor(self) -> dict:
        fields = self._checkpoint_fields()
        solver = type(self._rewind.solver)
        return {
            "stream": "newton",
            "solver": f"{solver.__module__}.{solver.__qualname__}",
            "cadence": "reset_and_every_physics_tick",
            "fields": [
                {"name": name, "shape": list(row.shape), "dtype": str(row.dtype).removeprefix("torch.")}
                for name, row in fields.items()
            ],
        }

    def record_post_physics_decimation_step(self):
        # RecorderManager consumes these views before the next callback.
        return "newton", {name: row.unsqueeze(0) for name, row in self._checkpoint_fields().items()}

    def restore(self, episode, tick: int) -> dict[str, torch.Tensor]:
        """Restore one HDF5 episode row in place without advancing simulation.

        Check the task, clock and runtime metadata before calling this method.
        Returns the selected source tensors for callers verifying a branch.
        """
        if tick < 0:
            raise ValueError("The checkpoint tick must be nonnegative.")
        group = episode["newton"]
        if any(tick >= len(field) for field in group.values()):
            raise ValueError(f"Missing Newton checkpoint row {tick}")
        return self.restore_rows({name: field[tick] for name, field in group.items()})

    def restore_rows(self, checkpoint) -> dict[str, torch.Tensor]:
        """Apply a selected CPU checkpoint on the simulation thread after validating task metadata."""
        rewind = self._bind()
        snapshot = rewind.from_rows(checkpoint)
        rewind.restore(snapshot)
        return {name: torch.as_tensor(checkpoint[name]) for name in snapshot}
