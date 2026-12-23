# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Check compatibility at the public LeRobot and simulation reader boundaries."""

from contextlib import closing

import numpy as np
import pytest


def test_control_and_simulation_clocks(tmp_path):
    """Training uses pre-action state. The final reset-inclusive physics row has no next command."""
    pytest.importorskip("lerobot.datasets.lerobot_dataset")
    from episode_io import NumpyAdapter, Recorder
    from episode_io.lerobot import LeRobotEpisode, LeRobotWriter
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from lerobot.datasets.streaming_dataset import StreamingLeRobotDataset

    names = {"action": ["left", "right"], "observation.state": ["left", "right"]}
    root = tmp_path / "example"
    writer = LeRobotWriter(
        root,
        fps=100,
        stride=2,
        task="move",
        robot_type="example",
        names=names,
        aliases={"physics/positions": "motion/poses"},
    )
    adapter = NumpyAdapter(episode_id="0", task="move", policy_fields=("actions",))
    capture = Recorder(adapter, writer.write, 0.005)
    actions = np.array([[np.pi, 0.1], [-0.3, np.e]], dtype=np.float64)
    q = np.arange(10, dtype=np.float32).reshape(5, 2)
    with closing(writer):
        for i, ticks in enumerate(([0, 1, 2], [3, 4])):
            positions = q[ticks]
            fields = {
                "actions": actions[i : i + 1],
                "observation.state": q[2 * i : 2 * i + 1],
                "motion/poses": positions,
                "physics/positions": positions,
                "physics/flags": np.array(ticks, dtype=np.int32),
            }
            capture.write(
                fields,
                {
                    "actions": [2 * i],
                    "observation.state": [2 * i],
                    "motion/poses": ticks,
                    "physics/positions": ticks,
                    "physics/flags": ticks,
                },
            )
        counts = capture.manifest()["counts"].copy()
        with pytest.raises(ValueError, match="layout"):
            capture.write({"motion/poses": np.zeros((1, 3), dtype=np.float32)}, {"motion/poses": [5]})
        with pytest.raises(ValueError, match="integers"):
            capture.write({"motion/poses": np.zeros((1, 2), dtype=np.float32)}, {"motion/poses": [5.5]})
        assert capture.manifest()["counts"] == counts
        writer.finish({}, capture.manifest())

    data = LeRobotDataset("local/episode", root=root)
    assert len(data) == 2
    np.testing.assert_array_equal(data[1]["observation.state"].numpy(), [4, 5])
    streaming = StreamingLeRobotDataset("local/episode", root=root, shuffle=False, repeat=False)
    seen = set()
    for row in streaming:
        index = row["frame_index"].item()
        seen.add(index)
        np.testing.assert_allclose(row["action"].numpy(), actions[index], rtol=1e-7)
    assert seen == {0, 1}
    with closing(LeRobotEpisode(root)) as episode:
        assert episode.read("actions", step=2).tobytes() == actions[1].tobytes()
        np.testing.assert_array_equal(episode.read("physics/positions", timestamp_ns=20000000), [8, 9])
        assert episode.read("physics/flags", step=1).dtype == np.int32
        with pytest.raises(KeyError):
            episode.read("actions", step=4)
    (path,) = (root / "data").rglob("*.parquet")
    path.write_bytes(path.read_bytes() + b"changed")
    with pytest.raises(ValueError, match="control file differs"):
        LeRobotEpisode(root)


@pytest.mark.parametrize("mismatch", ["payload", "coverage"])
def test_invalid_simulation_alias_cannot_publish(tmp_path, mismatch):
    """A rejected or partially shared field cannot produce a manifest its reader rejects."""
    pytest.importorskip("lerobot.datasets.lerobot_dataset")
    from episode_io import NumpyAdapter, Recorder
    from episode_io.lerobot import LeRobotWriter

    writer = LeRobotWriter(
        tmp_path,
        fps=100,
        stride=1,
        task="move",
        robot_type="example",
        names={"action": ["joint"], "observation.state": ["joint"]},
        aliases={"physics/positions": "motion/poses"},
    )
    capture = Recorder(NumpyAdapter(episode_id="0", task="move", policy_fields=("actions",)), writer.write, 0.01)

    def write(step, alias):
        rows = np.full((1, 1), step, dtype=np.float32)
        fields = {"actions": rows, "observation.state": rows, "motion/poses": rows}
        if alias is not None:
            fields["physics/positions"] = np.full_like(rows, alias)
        capture.write(fields, {name: [step] for name in fields})

    with closing(writer):
        write(0, 0)
        if mismatch == "payload":
            with pytest.raises(ValueError, match="Shared fields differ"):
                write(1, 2)
            assert capture.manifest()["counts"]["actions"] == 1
            with pytest.raises(RuntimeError, match="failed take"):
                writer.finish({}, capture.manifest())
        else:
            write(1, None)
            with pytest.raises(ValueError, match="different coverage"):
                writer.finish({}, capture.manifest())
    assert not (tmp_path / "simulation/manifest.json").exists()


def test_reopened_journal_reads_acknowledged_prefix(tmp_path):
    from episode_io.journal import ArrayJournal

    journal = ArrayJournal(tmp_path / "journal")
    journal.append({"actions": np.array([3])}, {})
    journal.append({"actions": np.array([4]), "suffix": np.array([9])}, {})
    reopened = ArrayJournal.reopen(journal.directory, 1)
    np.testing.assert_array_equal(reopened.read("actions"), [3])
    assert reopened.read("suffix") is None
