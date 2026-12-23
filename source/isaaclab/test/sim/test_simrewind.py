# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Check the public session contract without depending on a physics engine."""

from dataclasses import replace

import pytest

from isaaclab.simrewind import Backend, Capabilities, SimRewind

pytestmark = pytest.mark.unit


class WholeScene(Backend[tuple[int, ...]]):
    capabilities = Capabilities("whole_scene", 2)

    def __init__(self):
        self.live = [10, 20]
        self.restores = 0

    def capture(self):
        return tuple(self.live)

    def restore(self, saved):
        self.restores += 1
        self.live[:] = saved


class ParallelScene(WholeScene):
    capabilities = Capabilities("parallel", 2, repeatable_mode=True, fanout=True)

    def restore_worlds(self, sources):
        self.restore([state[world] for state, world in sources])


def test_whole_scene_backend():
    """An ordered batch works even when a backend only supports whole-scene restore."""
    engine = WholeScene()
    with pytest.raises(ValueError, match="repeatable"):
        SimRewind(engine, require_repeatable=True)
    session = SimRewind(engine)
    saved = session.capture(0)
    engine.live[:] = [3, 4]
    with pytest.raises(NotImplementedError, match="fan-out"):
        session.restore_worlds([(saved, 0), (saved, 0)])
    assert engine.live == [3, 4]
    assert session.restore_worlds([(saved, 0), (saved, 1)]) == 0
    assert engine.live == [10, 20]
    assert engine.restores == 1


def test_reusable_parents_and_stable_destinations():
    """Capture the entire mapping before converting user-supplied integer indices."""
    engine = ParallelScene()
    session = SimRewind(engine, require_repeatable=True)
    first = session.capture(5)
    engine.live[:] = [30, 40]
    second = session.capture(5)

    class FirstWorld:
        def __index__(self):
            rows.pop()
            return 0

    rows = [(first, FirstWorld()), (second, 1)]
    assert session.restore_worlds(rows, expected_tick=5) == 5
    assert engine.live == [10, 40]
    session.restore_worlds([(first, 1)] * 2)
    assert engine.live == [20, 20]
    assert session.restore(first) == 5
    assert engine.live == [10, 20]


def test_invalid_requests_never_reach_backend():
    """A foreign session, mixed tick, incomplete batch or invalid index must fail atomically."""
    engine = ParallelScene()
    session = SimRewind(engine)
    first = session.capture(5)
    other_time = session.capture(6)
    foreign = SimRewind(engine).capture(5)
    engine.live[:] = [30, 40]
    for rows in (
        [],
        [(first, 0)],
        [(first, 0)] * 3,
        [(first, 0), (foreign, 1)],
        [(first, 0), (other_time, 0)],
        [(first, 0), (object(), 1)],
    ):
        with pytest.raises(ValueError):
            session.restore_worlds(rows)
    for invalid in (-1, True, 1.2, "0", 2, 2**64):
        with pytest.raises((TypeError, ValueError)):
            session.restore_worlds([(first, 0), (first, invalid)])
    for invalid in (-1, False, 2.5, "1"):
        with pytest.raises((TypeError, ValueError)):
            session.capture(invalid)
        with pytest.raises(ValueError):
            session.restore(replace(first, tick=invalid))
    with pytest.raises(ValueError, match="session"):
        session.restore(foreign)
    with pytest.raises(ValueError, match="tick"):
        session.restore(first, expected_tick=4)
    with pytest.raises(ValueError, match="tick"):
        session.restore_worlds([(first, 0)] * 2, expected_tick=6)
    assert engine.restores == 0
    assert engine.live == [30, 40]


def test_positive_world_count():
    """A backend must describe a nonempty, integer world layout."""
    for count in (0, -1, False, 2.5):
        with pytest.raises((TypeError, ValueError)):
            Capabilities("example", count)
