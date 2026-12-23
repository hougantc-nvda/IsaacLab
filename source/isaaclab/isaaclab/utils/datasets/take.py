# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Locate and open one recorded take, whichever layout stores it."""

from __future__ import annotations

import json
from collections.abc import Mapping
from contextlib import ExitStack, closing
from pathlib import Path


def locate_take(path: str | Path, episode: str = "demo_0") -> tuple[Path, str, bool]:
    """Resolve a recording path to the take it names.

    Args:
        path: An HDF5 recording file, a directory holding ``episodes.hdf5``, a LeRobot take directory,
            or a LeRobot recording session. LeRobot layouts need the ``episode_io`` package.
        episode: Episode of an HDF5 recording, or take of a LeRobot session.

    Returns:
        The take's file or directory, the episode's name inside it, and whether it is a LeRobot take.

    Raises:
        ValueError: If a standalone LeRobot take is asked for another episode than ``demo_0``.
    """
    path = Path(path)
    if (path / "session.json").is_file():
        from episode_io.journal import resolve_take  # noqa: PLC0415

        path, episode = resolve_take(path, episode), "demo_0"
    lerobot = (path / "simulation/manifest.json").is_file()
    if lerobot and episode != "demo_0":
        raise ValueError("A standalone LeRobot take contains only demo_0.")
    return path, episode, lerobot


def open_take(stack: ExitStack, path: str | Path, episode: str = "demo_0") -> tuple[Mapping, dict | None]:
    """Open a recorded take for reading.

    Args:
        stack: Receives the open take; closing it closes the take's files.
        path: A recording path, as :func:`locate_take` accepts it.
        episode: Episode of an HDF5 recording, or take of a LeRobot session.

    Returns:
        The episode's recorded fields, and its capture header or None for a recording that predates it.

    Raises:
        FileNotFoundError: If the path holds no recording.
    """
    path, episode, lerobot = locate_take(path, episode)
    if lerobot:
        from episode_io.lerobot import LeRobotEpisode  # noqa: PLC0415

        demo = stack.enter_context(closing(LeRobotEpisode(path)))
        return demo, demo.header
    import h5py  # noqa: PLC0415

    file = path / "episodes.hdf5" if path.is_dir() else path
    if not file.is_file():
        raise FileNotFoundError(f"No recording at {path}")
    dataset = stack.enter_context(h5py.File(file, "r"))
    return dataset[f"data/{episode}"], json.loads(dataset["data"].attrs.get("env_args", "{}")).get("recording")
