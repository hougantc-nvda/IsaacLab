# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Readable, bounded array blocks retained until a complete take is published."""

import json
import os
from pathlib import Path

import numpy as np


def sync_directory(path: Path) -> None:
    """Persist directory entries. Platforms that cannot open a directory, such as Windows, skip this."""
    if not hasattr(os, "O_DIRECTORY"):
        return
    descriptor = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def write_json(path: Path, value: dict) -> None:
    """Replace metadata only after its complete UTF-8 representation is durable."""
    payload = json.dumps(value, allow_nan=False, separators=(",", ":"))
    pending = path.with_suffix(path.suffix + ".pending")
    with pending.open("w") as output:
        output.write(payload + "\n")
        output.flush()
        os.fsync(output.fileno())
    pending.replace(path)
    sync_directory(path.parent)


class ArrayJournal:
    """Store independent NPZ blocks; no open Parquet footer or training stack is needed to read them.

    Paths are private to the owning recording session. A block rename is its commit
    point. Interrupted ``.pending`` files are never treated as accepted blocks.
    Read operations materialize only explicitly requested fields or one whole block.
    """

    def __init__(self, directory: Path):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=False)
        sync_directory(self.directory.parent)
        self.count = 0

    def append(self, values, indices):
        path = self.directory / f"{self.count:08d}.npz"
        pending = path.with_suffix(".pending")
        arrays = {f"values/{name}": value for name, value in values.items()}
        arrays.update({f"indices/{name}": index for name, index in indices.items()})
        if any(array.dtype.hasobject for array in arrays.values()):
            raise ValueError("Recording journals do not support object arrays.")
        with pending.open("xb") as output:
            np.savez(output, **arrays)
            output.flush()
            os.fsync(output.fileno())
        pending.rename(path)
        sync_directory(self.directory)
        self.count += 1

    def read(self, name):
        pieces = []
        for i in range(self.count):
            path = self.directory / f"{i:08d}.npz"
            with np.load(path, allow_pickle=False) as block:
                key = f"values/{name}"
                if key in block:
                    pieces.append(block[key])
        return np.concatenate(pieces) if pieces else None

    @classmethod
    def reopen(cls, directory, count):
        """Reopen exactly the durable prefix acknowledged by its owner metadata."""
        journal = cls.__new__(cls)
        journal.directory = Path(directory)
        journal.count = count
        if not isinstance(count, int) or count < 0:
            raise ValueError("Invalid journal block count")
        if any(not (journal.directory / f"{i:08d}.npz").is_file() for i in range(count)):
            raise ValueError("Incomplete recording journal")
        return journal

    @staticmethod
    def blocks(directory, count=None):
        paths = (
            sorted(Path(directory).glob("*.npz"))
            if count is None
            else [Path(directory) / f"{i:08d}.npz" for i in range(count)]
        )
        for path in paths:
            with np.load(path, allow_pickle=False) as block:
                values = {name[7:]: block[name] for name in block.files if name.startswith("values/")}
                indices = {name[8:]: block[name] for name in block.files if name.startswith("indices/")}
                yield values, indices


def resolve_take(directory: Path, episode: str = "demo_0") -> Path:
    """Resolve a completed session take, or preserve a legacy single-dataset path."""
    directory = Path(directory)
    index = directory / "session.json"
    if not index.is_file():
        if episode != "demo_0":
            raise ValueError("A standalone LeRobot dataset contains only demo_0.")
        return directory
    manifest = json.loads(index.read_text())
    if (manifest.get("format"), manifest.get("version")) != ("episode_io.lerobot_session", 1):
        raise ValueError("Unsupported LeRobot recording session.")
    try:
        relative = Path(manifest["takes"][episode]["path"])
    except KeyError as exc:
        raise KeyError(f"No published take {episode}") from exc
    target = (directory / relative).resolve()
    if relative.is_absolute() or not target.is_relative_to((directory / "takes").resolve()):
        raise ValueError("Invalid take path in session manifest.")
    return target
