# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Save and branch live physics at caller-supplied ticks, independently of the simulator."""

from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass, field
from operator import index
from typing import Generic, SupportsIndex, TypeVar

__all__ = ["Backend", "Capabilities", "Checkpoint", "SimRewind"]

Storage = TypeVar("Storage")


def _integer(value: SupportsIndex, name: str) -> int:
    # Accept integral array scalars without silently truncating floats or wrapping large IDs.
    if isinstance(value, bool):
        raise TypeError(f"{name} must be an integer")
    try:
        result = index(value)
    except TypeError:
        raise TypeError(f"{name} must be an integer") from None
    if result < 0:
        raise ValueError(f"{name} must be nonnegative")
    return result


@dataclass(frozen=True)
class Capabilities:
    """Operations supported by a bound backend.

    Repeatability applies within the configured runtime and device. Fan-out
    allows mixing and repeating worlds from different same-tick checkpoints.
    """

    engine: str
    worlds: int
    repeatable_mode: bool = False
    fanout: bool = False

    def __post_init__(self):
        if not _integer(self.worlds, "world count"):
            raise ValueError("At least one world is required")


class Backend(ABC, Generic[Storage]):
    """Bind one fixed model and live simulation. Validate before modifying live state."""

    @property
    @abstractmethod
    def capabilities(self) -> Capabilities:
        """Report the configured mode and the operations available for this session."""

    @abstractmethod
    def capture(self) -> Storage:
        """Return independent storage covering the state needed for a physics step."""

    @abstractmethod
    def restore(self, saved: Storage) -> None:
        """Restore all worlds in place. Reject incompatible or invalid storage."""

    def restore_worlds(self, sources: Sequence[tuple[Storage, int]]) -> None:
        """Optional. Each (storage, source world) populates one destination in order."""
        raise NotImplementedError(f"{self.capabilities.engine} does not support world fan-out")


@dataclass(frozen=True, eq=False, slots=True)
class Checkpoint(Generic[Storage]):
    """Opaque physics state belonging to one SimRewind session."""

    tick: int
    _owner: object = field(repr=False)
    _payload: Storage = field(repr=False)


class SimRewind(Generic[Storage]):
    """Coordinate snapshots for one live physics session on one execution stream.

    Recreate the session when the model, solver, buffers or settings change.
    The caller owns clocks, random generators, controllers and other external
    state. Restore those before supplying the next input.
    """

    def __init__(self, backend: Backend[Storage], *, require_repeatable: bool = False):
        self._backend = backend
        self._owner = object()
        if require_repeatable and not self.capabilities.repeatable_mode:
            raise ValueError(f"{self.capabilities.engine} is not in repeatable mode")

    @property
    def capabilities(self) -> Capabilities:
        """Return the bound backend's live configuration."""
        return self._backend.capabilities

    def capture(self, tick: int) -> Checkpoint[Storage]:
        """Save the state after a completed physics step, without advancing it."""
        tick = _integer(tick, "tick")
        return Checkpoint(tick, self._owner, self._backend.capture())

    def _check(self, checkpoint: Checkpoint[Storage], tick: int | None) -> None:
        if not isinstance(checkpoint, Checkpoint) or checkpoint._owner is not self._owner:
            raise ValueError("Checkpoint belongs to a different SimRewind session")
        if type(checkpoint.tick) is not int or checkpoint.tick < 0:
            raise ValueError("Invalid checkpoint tick")
        if tick is not None and checkpoint.tick != tick:
            raise ValueError(f"Expected checkpoint tick {tick}, got {checkpoint.tick}")

    def restore(self, checkpoint: Checkpoint[Storage], *, expected_tick: int | None = None) -> int:
        """Restore the original world order. Return the application tick only on success."""
        self._check(checkpoint, None if expected_tick is None else _integer(expected_tick, "tick"))
        self._backend.restore(checkpoint._payload)
        return checkpoint.tick

    def restore_worlds(
        self, sources: Sequence[tuple[Checkpoint[Storage], int]], *, expected_tick: int | None = None
    ) -> int:
        """Resume a complete batch from one or more same-tick checkpoints, allowing duplicates."""
        # Freeze the mapping before converting caller-defined integer indices.
        sources = tuple((saved, world) for saved, world in sources)
        count = self.capabilities.worlds
        if len(sources) != count:
            raise ValueError(f"Expected exactly {count} destination worlds")
        tick = None if expected_tick is None else _integer(expected_tick, "tick")
        rows = []
        for saved, world in sources:
            self._check(saved, tick)
            tick = saved.tick
            world = _integer(world, "source world")
            if world >= count:
                raise ValueError(f"Source world {world} outside [0, {count})")
            rows.append((saved._payload, world))

        # A full, ordered batch needs no gather support or temporary storage.
        first = rows[0][0]
        if all(payload is first and world == i for i, (payload, world) in enumerate(rows)):
            self._backend.restore(first)
        elif self.capabilities.fanout:
            self._backend.restore_worlds(rows)
        else:
            raise NotImplementedError(f"{self.capabilities.engine} does not support world fan-out")
        return sources[0][0].tick
