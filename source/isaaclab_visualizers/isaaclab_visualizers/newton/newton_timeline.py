# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Physics checkpoints the Newton window records or loads, scrubs and resumes from."""

from __future__ import annotations

from collections.abc import Mapping
from contextlib import ExitStack
from pathlib import Path

import warp as wp
from isaaclab_newton.simrewind import NewtonRewindBackend

from isaaclab.sim import SimulationContext
from isaaclab.utils.datasets import open_take


class PhysicsTimeline:
    """Record the physics state after completed steps, or load a recorded take, and put a frame back.

    Recorded frames hold every world and stay on the simulation device. A take's frames stay in its
    file and are read when restored. Restoring a frame rewinds physics only: task counters, commands,
    controllers, sensors and policy memory keep their current values. Physics that advances from an
    earlier frame replaces the frames after it.
    """

    MEMORY_BUDGET = 512 * 2**20
    """Device memory [bytes] the recorded frames may use; the oldest one is dropped beyond it."""

    MAX_FRAMES = 10_000
    """Largest number of recorded frames kept, however small each one is."""

    def __init__(self, sim: SimulationContext):
        self._sim = sim
        self._solver = None
        self._rewind: NewtonRewindBackend | None = None
        self._unsupported = ""
        self._frames: list[tuple[int, dict[str, wp.array] | int]] = []
        """Physics steps since the first frame, and the checkpoint or its row in the take, of each frame."""
        self._track: Mapping | None = None
        self._take = ExitStack()
        self._scratch = None
        self._capacity = 0
        self._live_step = -1
        """Physics step count at which the live state was the frame at :attr:`cursor`."""
        self.cursor = -1
        """Frame the live physics state was last captured into or restored from."""
        self.recording = False
        """Whether :meth:`update` appends a frame for each new physics step."""

    def __len__(self) -> int:
        return len(self._frames)

    @property
    def unsupported(self) -> str:
        """Why the live solver cannot be recorded, or an empty string when it can."""
        manager = self._sim.backend_manager
        solver = manager.backend.solver
        if solver is not self._solver:  # the backend builds a new solver when it restarts
            self.clear()
            self._solver, self._rewind, self._unsupported = solver, None, ""
            try:
                self._rewind = NewtonRewindBackend.from_manager(manager)
            except NotImplementedError as exc:
                self._unsupported = str(exc)
        return self._unsupported or self._rewind.unsupported

    @property
    def on_frame(self) -> bool:
        """Whether the live physics state is still the frame at :attr:`cursor`."""
        return bool(self._frames) and self._sim.get_physics_step_count() == self._live_step

    def seconds(self, index: int) -> float:
        """Return the simulated time of a frame, measured from the first frame [s]."""
        return self._frames[index][0] * self._sim.get_physics_dt()

    def clear(self) -> None:
        """Drop every frame and close the loaded take."""
        self._frames.clear()
        self._take.close()
        self._track = self._scratch = None
        self._capacity = 0
        self._live_step = self.cursor = -1

    def update(self) -> None:
        """Follow the live simulation: drop the frames it branched away from, and record the new step."""
        if self.unsupported or self.on_frame:
            return
        del self._frames[self.cursor + 1 :]
        if self.recording:
            self._append(evict=True)

    def seek(self, index: int) -> None:
        """Restore a frame in place, without advancing physics.

        Live physics that is not on a frame is recorded first, so it stays reachable as the last frame.

        Raises:
            ValueError: If the frame cannot be restored, as after a solver overflow.
        """
        self.update()
        if not self._frames:
            return
        if not self.on_frame:
            self._append(evict=False)
        index = min(max(index, 0), len(self._frames) - 1)
        frame = self._frames[index][1]
        self._rewind.restore(self._rows(self._track, frame) if isinstance(frame, int) else frame)
        self.cursor = index
        self._live_step = self._sim.get_physics_step_count()

    def load(self, track: Mapping) -> None:
        """Replace the frames with a take's Newton checkpoint rows, and restore its first one.

        The live solver must be the one the take was recorded with: same model, settings and runtime,
        and so a single environment. An unusable take leaves the live physics and the frames as they were.

        Args:
            track: The take's ``newton`` group: each checkpoint field's rows, one per physics tick
                starting at reset. The rows are read when a frame is restored, so the take must stay open.

        Raises:
            NotImplementedError: If the live solver cannot be recorded.
            ValueError: If the rows do not belong to the live solver or cannot be restored.
        """
        if self.unsupported:
            raise NotImplementedError(self.unsupported)
        counts = {len(field) for field in track.values()}
        if len(counts) != 1 or not min(counts):
            raise ValueError("The take's Newton checkpoint fields are empty or differ in length.")
        self._rewind.restore(self._rows(track, 0))  # validated before anything live or any frame changes
        self.clear()
        self._track = track
        self._frames = [(row, row) for row in range(counts.pop())]
        self.cursor = 0
        self._live_step = self._sim.get_physics_step_count()

    def load_take(self, path: str | Path, episode: str = "demo_0") -> None:
        """Open a recorded take and :meth:`load` its Newton checkpoints.

        Args:
            path: An HDF5 recording file, a directory holding ``episodes.hdf5``, a LeRobot take
                directory, or a LeRobot recording session, whose takes need the ``episode_io`` package.
            episode: Episode of an HDF5 recording, or take of a LeRobot session.

        Raises:
            FileNotFoundError: If the path holds no recording.
            ValueError: If the take has no Newton checkpoints, or :meth:`load` refuses them.
        """
        with ExitStack() as take:
            demo, header = open_take(take, path, episode)
            if "newton" not in demo:
                raise ValueError("This take has no Newton checkpoints; it only supports visual playback.")
            dt = (header or {}).get("timing", {}).get("physics_dt_s")
            if dt is not None and dt != self._sim.get_physics_dt():
                raise ValueError(f"The take's physics step is {dt} s, not {self._sim.get_physics_dt()} s.")
            self.load(demo["newton"])
            self._take = take.pop_all()

    def _rows(self, track: Mapping, row: int) -> dict[str, wp.array]:
        """Read one row of a take into the reusable device checkpoint."""
        self._scratch = self._rewind.from_rows({name: field[row] for name, field in track.items()}, out=self._scratch)
        return self._scratch

    def _append(self, *, evict: bool) -> None:
        """Record the live state as the last frame, dropping the oldest recorded one beyond the limits."""
        step = self._sim.get_physics_step_count()
        elapsed = self._frames[-1][0] + step - self._live_step if self._frames else 0
        first = next((i for i, frame in enumerate(self._frames) if not isinstance(frame[1], int)), len(self._frames))
        full = evict and 0 < self._capacity <= len(self._frames) - first
        spare = self._frames.pop(first)[1] if full else None
        fields = self._rewind.capture(out=spare)
        if not self._capacity:
            size = sum(array.capacity for array in fields.values())
            self._capacity = max(2, min(self.MAX_FRAMES, self.MEMORY_BUDGET // size))
        self._frames.append((elapsed, fields))
        self.cursor = len(self._frames) - 1
        self._live_step = step
