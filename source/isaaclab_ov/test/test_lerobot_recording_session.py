# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Validate live recorder lifecycle against real LeRobot storage and public readers."""

import json
import shutil
from contextlib import closing
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from isaaclab.managers import RecorderManager, RecorderManagerBaseCfg, RecorderTerm, RecorderTermCfg
from isaaclab.utils import configclass

pytestmark = pytest.mark.unit


@configclass
class SessionCfg(RecorderManagerBaseCfg):
    capture = RecorderTermCfg(class_type=RecorderTerm)
    export_in_record_pre_reset = True
    export_in_close = True


def session(tmp_path, *, max_control_bytes=1024, max_control_frames=100):
    pytest.importorskip("lerobot.datasets.lerobot_dataset")
    from episode_io import RecorderFactory
    from isaaclab_ov.lerobot_stream import LeRobotMotionStream

    class ShortBlocks(LeRobotMotionStream):
        chunk_steps = 2

    sim = SimpleNamespace(step=0, is_playing=lambda: True)
    sim.get_physics_step_count = lambda: sim.step
    env = SimpleNamespace(
        num_envs=1,
        device="cpu",
        physics_dt=0.01,
        sim=sim,
        cfg=SimpleNamespace(
            decimation=1, sim=SimpleNamespace(dt=0.01, render_interval=1), scene=SimpleNamespace(num_envs=1)
        ),
    )
    root = tmp_path / "session"
    cfg = SessionCfg(
        dataset_export_dir_path=str(root),
        dataset_file_handler_class_type=ShortBlocks,
        stream_recorder_factory=RecorderFactory(),
    )
    manager = RecorderManager(cfg, env)
    (root / "simulation/scene.usdc").write_bytes(b"scene fixture; these tests do not render")
    manager.set_recording_metadata(
        {
            "timing": {"physics_dt_s": 0.01, "physics_steps_per_action": 1},
            "application": {
                "lerobot": {
                    "task": "test motion",
                    "robot_type": "test",
                    "names": {"action": ["joint"], "observation.state": ["joint"]},
                    "max_control_bytes": max_control_bytes,
                    "max_control_frames": max_control_frames,
                }
            },
        }
    )
    return root, manager


def record(manager, value):
    manager.add_to_episodes("actions", torch.tensor([[value]], dtype=torch.float64))
    manager.add_to_episodes("observation.state", torch.tensor([[value - 1]], dtype=torch.float64))
    manager.record_post_physics_decimation_step()
    manager._env.sim.step += 1  # Both control fields belong to the tick just recorded.


def test_reset_snapshot_and_repeated_take_publication(tmp_path):
    """Snapshots include flushed blocks; reset exports independent takes with clocks starting at zero."""
    root, manager = session(tmp_path)
    from episode_io.journal import resolve_take
    from episode_io.lerobot import LeRobotEpisode
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    try:
        for value in (1.0, 2.0, 3.0, 4.0, 5.0):
            record(manager, value)
        assert manager.get_episode(0).data["actions"].flatten().tolist() == [1, 2, 3, 4, 5]
        manager.record_pre_reset([0])
        manager.reset([0])
        record(manager, 91.0)
        record(manager, 92.0)
        manager.reset([0])  # Explicit discard must not affect the first published take.
        record(manager, 7.0)
        record(manager, 8.0)
        manager.record_pre_reset([0])
        manager.reset([0])
        record(manager, 12.0)  # Close must export the final take.
    finally:
        manager.close()
    manager.close()
    assert manager.exported_failed_episode_count == 3
    expected = ([1, 2, 3, 4, 5], [7, 8], [12])
    for index, actions in enumerate(expected):
        take = resolve_take(root, f"demo_{index}")
        dataset = LeRobotDataset("local/episode", root=take)
        assert len(dataset) == len(actions)
        assert dataset[0]["action"].item() == actions[0]
        with closing(LeRobotEpisode(take)) as episode:
            for field in ("actions", "observation.state"):
                np.testing.assert_array_equal(episode.step_indices(field), np.arange(len(actions)))
            assert episode.read("actions", step=0).item() == actions[0]
            np.testing.assert_array_equal(episode["actions"].flatten(), actions)
    assert list((root / ".pending").iterdir()) == []


def test_failed_publication_retains_journal_and_can_retry(tmp_path, monkeypatch):
    """A failed official export exposes no take, preserves accepted samples, and permits retry."""
    root, manager = session(tmp_path)
    from episode_io.journal import ArrayJournal, resolve_take
    from episode_io.lerobot import LeRobotEpisode, LeRobotWriter

    record(manager, 3.0)
    record(manager, 4.0)
    original = LeRobotWriter.finish

    def fail_export(*_args):
        raise OSError("injected publication failure")

    monkeypatch.setattr(LeRobotWriter, "finish", fail_export)
    with pytest.raises(OSError, match="injected publication failure"):
        manager.export_episodes()
    assert json.loads((root / "session.json").read_text())["takes"] == {}
    assert list((root / "takes").iterdir()) == []
    journals = list((root / ".pending").iterdir())
    assert len(journals) == 1
    blocks = list(ArrayJournal.blocks(journals[0]))
    np.testing.assert_array_equal(blocks[0][0]["actions"].flatten(), [3, 4])
    monkeypatch.setattr(LeRobotWriter, "finish", original)
    # A failure after the take rename must retry only its index publication.
    import episode_io.journal as journal_api

    write_json = journal_api.write_json

    def fail_index(path, value):
        if path.name == "session.json":
            raise OSError("injected session index failure")
        write_json(path, value)

    monkeypatch.setattr(journal_api, "write_json", fail_index)
    with pytest.raises(OSError, match="session index failure"):
        manager.export_episodes()
    assert len(list((root / "takes").iterdir())) == 1
    assert json.loads((root / "session.json").read_text())["takes"] == {}
    with pytest.raises(RuntimeError, match="Retry export or close for recovery"):
        manager.reset([0])
    assert journals[0].is_dir()
    monkeypatch.setattr(journal_api, "write_json", write_json)
    remove = shutil.rmtree

    def fail_cleanup(path, *args, **kwargs):
        if path == journals[0]:
            (path / "state.json").unlink()
            raise OSError("injected cleanup failure")
        return remove(path, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(shutil, "rmtree", fail_cleanup)
        with pytest.raises(OSError, match="cleanup failure"):
            manager.export_episodes()
    with closing(LeRobotEpisode(resolve_take(root))) as episode:
        for field in ("actions", "observation.state"):
            np.testing.assert_array_equal(episode.step_indices(field), [0, 1])
        assert episode.read("actions", step=1).item() == 4
    manager.export_episodes()
    manager.close()
    assert len(list((root / "takes").iterdir())) == 1
    assert not journals[0].exists()
    assert manager.exported_failed_episode_count == 1


@pytest.mark.parametrize("limit", ["max_control_bytes", "max_control_frames"])
def test_control_memory_limit_preserves_accepted_blocks(tmp_path, limit):
    """Reject an oversized block before journaling it, preserving the previously accepted block."""
    root, manager = session(tmp_path, **{limit: 32 if limit == "max_control_bytes" else 2})
    from episode_io.journal import ArrayJournal

    record(manager, 1.0)
    record(manager, 2.0)
    assert manager.get_episode(0).data["actions"].shape == (2, 1)
    record(manager, 3.0)
    record(manager, 4.0)
    with pytest.raises(ValueError, match=limit):
        manager.export_episodes()
    with pytest.raises(ValueError, match=limit):
        manager.close()
    manager.close()
    (journal,) = (root / ".pending").iterdir()
    blocks = list(ArrayJournal.blocks(journal))
    assert len(blocks) == 1
    np.testing.assert_array_equal(blocks[0][0]["actions"].flatten(), [1, 2])
    assert json.loads((root / "session.json").read_text())["takes"] == {}

    # A fresh recovery owner publishes the acknowledged prefix after the failed writer closes.
    from episode_io.journal import resolve_take
    from episode_io.lerobot import LeRobotEpisode
    from isaaclab_ov.lerobot_stream import LeRobotMotionStream

    assert LeRobotMotionStream.recover(root, journal.name)
    with closing(LeRobotEpisode(resolve_take(root))) as episode:
        for field in ("actions", "observation.state"):
            np.testing.assert_array_equal(episode.step_indices(field), [0, 1])
        np.testing.assert_array_equal(episode["actions"].flatten(), [1, 2])
