# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Physics checkpoints the Newton window records or loads, scrubs and resumes from."""

from __future__ import annotations

from collections.abc import Mapping
from contextlib import ExitStack
from pathlib import Path

import numpy as np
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
            self._append()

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
            index = min(max(index, 0), len(self._frames))  # the new live tail is also selectable
            evicted = self._append(keep=index)
            if evicted is not None and evicted < index:
                index -= 1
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
        self._load(track, self._load_backend())

    def _load_backend(self) -> NewtonRewindBackend:
        # Unlike polling unsupported, checking a candidate take must not discard the old timeline.
        manager = self._sim.backend_manager
        if self._rewind is None or manager.backend.solver is not self._solver:
            return NewtonRewindBackend.from_manager(manager)
        if self._rewind.unsupported:
            raise NotImplementedError(self._rewind.unsupported)
        return self._rewind

    def _load(self, track: Mapping, rewind: NewtonRewindBackend) -> None:
        counts = {len(field) for field in track.values()}
        if len(counts) != 1 or not min(counts):
            raise ValueError("The take's Newton checkpoint fields are empty or differ in length.")
        first = rewind.from_rows({name: field[0] for name, field in track.items()})
        rewind.restore(first)
        self.clear()
        self._solver, self._rewind, self._unsupported = rewind.solver, rewind, ""
        self._scratch = first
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
            if header is not None and not isinstance(header, Mapping):
                raise ValueError("Invalid take capture header.")
            timing = (header or {}).get("timing", {})
            if not isinstance(timing, Mapping):
                raise ValueError("Invalid take timing descriptor.")
            dt = timing.get("physics_dt_s")
            if dt is not None and dt != self._sim.get_physics_dt():
                raise ValueError(f"The take's physics step is {dt} s, not {self._sim.get_physics_dt()} s.")
            rewind = self._load_backend()
            if hasattr(demo, "inventory"):  # LeRobot; HDF5 groups have no storage inventory.
                self._preflight_newton(demo, header, rewind)
            self._load(demo["newton"], rewind)
            self._take = take.pop_all()

    def _preflight_newton(self, demo, header, rewind: NewtonRewindBackend) -> None:
        """Match the capture contract, stored logical fields and ticks to the live Newton checkpoint."""
        serialization = (header or {}).get("serialization")
        version = serialization.get("version") if isinstance(serialization, Mapping) else None
        if type(version) is not int or version != 1:
            raise ValueError("Missing or unsupported Newton capture descriptor version.")
        terms = serialization.get("terms")
        if not isinstance(terms, Mapping):
            raise ValueError("Missing Newton capture descriptor terms.")
        descriptors = [term for term in terms.values() if isinstance(term, Mapping) and term.get("stream") == "newton"]
        if len(descriptors) != 1:
            raise ValueError("Expected one capture descriptor for the Newton stream.")
        descriptor = descriptors[0]
        solver = type(rewind.solver)
        if descriptor.get("solver") != f"{solver.__module__}.{solver.__qualname__}":
            raise ValueError("The take's Newton solver differs from the live solver.")
        if descriptor.get("cadence") != "reset_and_every_physics_tick":
            raise ValueError("Unsupported Newton checkpoint cadence.")
        inventory = demo.inventory
        if inventory["clocks"]["simulation"]["period_s"] != self._sim.get_physics_dt():
            raise ValueError("The take's simulation clock differs from the live physics step.")

        stored = {
            key.removeprefix("newton/"): field
            for key, field in inventory["fields"].items()
            if key.startswith("newton/")
        }
        live = rewind.capture()
        if stored.keys() != live.keys():
            raise ValueError("The stored Newton checkpoint fields differ from the live solver's fields.")
        layout = []
        ticks = None
        for name, array in live.items():
            row = wp.to_torch(array)
            shape, dtype = list(row.shape), str(row.dtype).removeprefix("torch.")
            field = stored[name]
            if field["shape"] != shape or field["dtype"] != dtype:
                raise ValueError(f"Incompatible stored Newton checkpoint field {name}.")
            layout.append({"name": name, "shape": shape, "dtype": dtype})
            if ticks is None:
                ticks = np.arange(field["rows"], dtype=np.int64)
            if not len(ticks) or not np.array_equal(demo.step_indices(f"newton/{name}"), ticks):
                raise ValueError(f"Newton checkpoint field {name} must cover every physics tick starting at reset.")
        if descriptor.get("fields") != layout:
            raise ValueError("The ordered Newton capture descriptor differs from the live checkpoint layout.")

    def _rows(self, track: Mapping, row: int) -> dict[str, wp.array]:
        """Read one row of a take into the reusable device checkpoint."""
        self._scratch = self._rewind.from_rows({name: field[row] for name, field in track.items()}, out=self._scratch)
        return self._scratch

    def _append(self, *, keep: int | None = None) -> int | None:
        """Record the live tail and return the index of the evicted device frame, sparing the selected one."""
        step = self._sim.get_physics_step_count()
        elapsed = self._frames[-1][0] + step - self._live_step if self._frames else 0
        first = next((i for i, frame in enumerate(self._frames) if not isinstance(frame[1], int)), len(self._frames))
        evicted = None
        spare = None
        if 0 < self._capacity <= len(self._frames) - first:
            evicted = first + 1 if keep == first else first
            spare = self._frames.pop(evicted)[1]
        fields = self._rewind.capture(out=spare)
        if not self._capacity:
            size = sum(array.capacity for array in fields.values())
            self._capacity = max(2, min(self.MAX_FRAMES, self.MEMORY_BUDGET // size))
        self._frames.append((elapsed, fields))
        self.cursor = len(self._frames) - 1
        self._live_step = step
        return evicted
