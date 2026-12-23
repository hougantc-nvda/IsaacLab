# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Timed tensor recording. Producers supply samples and consumers choose the storage format."""

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Protocol

import numpy as np


class Adapter(Protocol):
    """An adapter consumes time-major arrays and returns arrays plus their (step, nanoseconds) indices."""

    def encode(
        self, fields: Mapping[str, np.ndarray], steps: Mapping[str, list[int]], period_s: float
    ) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]: ...

    def manifest(self) -> dict: ...


class Recorder:
    """Deliver independently timed channels to a synchronous sink, once per bounded block.

    The producer owns buffering and clocks. A sink must consume the data before returning.
    Construct a new recorder for each episode. Names and tensor semantics belong to the producer.
    """

    def __init__(self, adapter: Adapter, sink: Callable, period_s: float):
        if not np.isfinite(period_s) or period_s <= 0:
            raise ValueError("Expected a positive finite step period")
        self.adapter = adapter
        self.sink = sink
        self.period_s = period_s
        self._last = {}
        self._counts = {}
        self._layouts = {}

    def write(self, fields: Mapping[str, np.ndarray], steps: Mapping[str, list[int]], **sink_options) -> None:
        """Record a block. A channel may be absent, appear late, or skip arbitrary steps."""
        if fields.keys() != steps.keys():
            raise ValueError("Each field needs its own step index")
        for name, rows in fields.items():
            if not name or any(part in ("", ".", "..") for part in name.split("/")) or "\0" in name:
                raise ValueError(f"Invalid field path {name!r}")
            layout = (rows.shape[1:], rows.dtype)
            if rows.dtype.hasobject or rows.ndim < 1 or self._layouts.get(name, layout) != layout:
                raise ValueError(f"Changed or unsupported layout for {name}")
            ticks = steps[name]
            if any(isinstance(tick, (bool, np.bool_)) or not isinstance(tick, (int, np.integer)) for tick in ticks):
                raise ValueError(f"Steps must be integers for {name}")
            if not len(rows) or len(rows) != len(ticks) or ticks[0] <= self._last.get(name, -1):
                raise ValueError(f"Invalid step index for {name}")
            if any(a >= b for a, b in zip(ticks, ticks[1:])):
                raise ValueError(f"Steps must increase for {name}")
        values, indices = self.adapter.encode(fields, steps, self.period_s)
        if values.keys() != fields.keys() or indices.keys() != fields.keys():
            raise ValueError("Adapter changed the selected channels")
        for name, rows in fields.items():
            value, index = values[name], indices[name]
            if rows.shape != value.shape or rows.dtype != value.dtype:
                raise ValueError(f"Adapter changed the layout of {name}")
            if index.shape != (len(rows), 2) or index.dtype != np.int64 or not np.array_equal(index[:, 0], steps[name]):
                raise ValueError(f"Adapter changed the step index of {name}")
        self.sink(values, indices, **sink_options)
        for name, ticks in steps.items():
            self._layouts[name] = (fields[name].shape[1:], fields[name].dtype)
            self._last[name] = ticks[-1]
            self._counts[name] = self._counts.get(name, 0) + len(ticks)

    def manifest(self) -> dict:
        """Describe successfully delivered samples separately from producer configuration."""
        return {
            "version": 1,
            "period_s": self.period_s,
            "counts": self._counts.copy(),
            "adapter": self.adapter.manifest(),
        }


class NumpyAdapter:
    """Index native arrays without requiring a simulator or a third-party sample SDK."""

    def __init__(self, *, episode_id: str, task: str, policy_fields=()):
        self.episode_id, self.task = episode_id, task
        self.policy_fields = tuple(policy_fields)

    def encode(self, fields, steps, period_s):
        indices = {
            name: np.asarray([(step, round(step * period_s * 1e9)) for step in ticks], dtype=np.int64)
            for name, ticks in steps.items()
        }
        return dict(fields), indices

    def manifest(self):
        return {
            "name": "numpy",
            "episode_id": self.episode_id,
            "task": self.task,
            "policy_fields": list(self.policy_fields),
        }


@dataclass(frozen=True)
class RecorderFactory:
    """Construct a timed recorder for a streaming sink using explicit application semantics.

    The factory is dependency injection: consumers need only its call/write/manifest
    contract and do not import this package. Sink options pass through unchanged.
    """

    adapter_factory: Callable = NumpyAdapter
    policy_fields: tuple[str, ...] = ()

    def __call__(self, *, sink: Callable, period_s: float, episode_id: str, task: str) -> Recorder:
        adapter = self.adapter_factory(episode_id=episode_id, task=task, policy_fields=self.policy_fields)
        return Recorder(adapter, sink, period_s)
