# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Read timed HDF5 fields without loading a simulator or the original sample adapter."""

import json

import numpy as np


class IndexedEpisode:
    """Borrow an open HDF5 episode group. Only the selected index and row are read on seek."""

    def __init__(self, group):
        self.group = group
        self.manifest = json.loads(group.attrs["stream_manifest"])
        if self.manifest["version"] != 1:
            raise ValueError("Unsupported stream manifest version")
        self.index = group.file["timelines"][group.name.rsplit("/", 1)[-1]]
        for name, count in self.manifest["counts"].items():
            if len(group[name]) != count or self.index[name].shape != (count, 2) or self.index[name].dtype != np.int64:
                raise ValueError(f"Invalid timeline for {name}")

    def row(self, name: str, *, step: int | None = None, timestamp_ns: int | None = None) -> int:
        """Return the exact row, rejecting gaps rather than using a stale sample."""
        if (step is None) == (timestamp_ns is None):
            raise ValueError("Supply exactly one step or timestamp_ns")
        column, target = (0, step) if step is not None else (1, timestamp_ns)
        index = self.index[name]
        lo, hi = 0, len(index)
        while lo < hi:
            mid = (lo + hi) // 2
            if index[mid, column] < target:
                lo = mid + 1
            else:
                hi = mid
        if lo == len(index) or index[lo, column] != target:
            raise KeyError(f"No {name} sample at {target}")
        return lo

    def read(self, name: str, **selection) -> np.ndarray:
        """Read only the requested field at an exact step or integer nanosecond timestamp."""
        return self.group[name][self.row(name, **selection)]
