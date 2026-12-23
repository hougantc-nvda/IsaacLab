# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause


"""Record a session of independently readable, atomically published LeRobot v3 takes."""

import json
import os
import shutil
import tempfile
import uuid
from pathlib import Path

import numpy as np
import torch
from filelock import FileLock

from isaaclab.utils.datasets.streaming import StreamingDatasetWriter


class LeRobotMotionStream(StreamingDatasetWriter):
    """Journal active arrays on disk and publish one standard LeRobot dataset per take.

    Explicit reset discards only the current unpublished take. Normal environment
    resets should export first. Close retains an unpublished journal for recovery.
    The official LeRobot exporter buffers controls, so each take is limited to
    64 MiB of raw controls by default (``application.lerobot.max_control_bytes``).
    Controls also have a 100,000-frame limit to bound the official exporter's per-frame objects.
    Both limits are configurable; export needs additional Python and library memory.

    Exceeding a limit stops the writer: the next recorder call raises, and no further
    sample is accepted. The samples accepted so far stay in the journal, and
    :meth:`recover` publishes them once this writer is closed. Export shorter takes or
    raise the limits before recording to avoid this.

    Publishing a take re-encodes it and syncs every file, on the thread that calls
    ``export_episodes()``. Expect a pause that grows with the take's length.
    """

    requires_index = True

    def __init__(self):
        super().__init__()
        self._publication_started = False

    def submit(self, fields, compress, steps=None):
        if fields and self._publication_started:
            raise RuntimeError("Retry publication or close the failed take before recording more samples.")
        super().submit(fields, compress, steps)

    def create(self, file_path, env_name=None):
        from episode_io.journal import sync_directory, write_json

        self.root = Path(file_path).parent
        self.root.mkdir(parents=True, exist_ok=False)
        (self.root / "simulation").mkdir()
        (self.root / "takes").mkdir()
        (self.root / ".pending").mkdir()
        self._lock = FileLock(str(self.root / ".writer.lock"))
        self._lock.acquire(timeout=0)
        self._metadata = {}
        self._journal = None
        self._control_bytes = 0
        self._control_frames = 0
        self._session = {"format": "episode_io.lerobot_session", "version": 1, "takes": {}}
        write_json(self.root / "session.json", self._session)
        sync_directory(self.root.parent)

    def add_env_args(self, metadata):
        self._metadata.update(metadata)

    def flush(self):
        from episode_io.journal import write_json

        if self._journal is not None and self._recorder is not None and not self._publication_started:
            write_json(
                self._journal.directory / "state.json",
                {
                    "format": "episode_io.active_take",
                    "version": 1,
                    "recording": self._metadata["recording"],
                    "streams": self._recorder.manifest(),
                    "control_bytes": self._control_bytes,
                    "control_frames": self._control_frames,
                    "blocks": self._journal.count,
                },
            )

    def _write_indexed(self, values, indices, *, compress):
        from episode_io.journal import ArrayJournal

        header = self._metadata["recording"]
        profile = header["application"]["lerobot"]
        if ("actions" in values) != ("observation.state" in values):
            raise ValueError("LeRobot requires paired pre-step observations and actions.")
        limit = profile.get("max_control_bytes", 64 * 1024 * 1024)
        if isinstance(limit, bool) or not isinstance(limit, int) or limit <= 0:
            raise ValueError("max_control_bytes must be a positive integer.")
        control_bytes = sum(values[key].nbytes for key in ("actions", "observation.state") if key in values)
        if self._control_bytes + control_bytes > limit:
            raise ValueError(f"LeRobot take exceeds max_control_bytes={limit}; export shorter takes.")
        frames = len(values["actions"]) if "actions" in values else 0
        frame_limit = profile.get("max_control_frames", 100_000)
        if isinstance(frame_limit, bool) or not isinstance(frame_limit, int) or frame_limit <= 0:
            raise ValueError("max_control_frames must be a positive integer.")
        if self._control_frames + frames > frame_limit:
            raise ValueError(f"LeRobot take exceeds max_control_frames={frame_limit}; export shorter takes.")
        if frames:
            stride = header["timing"]["physics_steps_per_action"]
            dt = header["timing"]["physics_dt_s"]
            expected = np.arange(self._control_frames, self._control_frames + frames) * stride
            for key in ("actions", "observation.state"):
                if (
                    values[key].ndim != 2
                    or len(values[key]) != frames
                    or not np.array_equal(indices[key][:, 0], expected)
                    or not np.array_equal(indices[key][:, 1], np.rint(expected * dt * 1e9).astype(np.int64))
                ):
                    raise ValueError("LeRobot requires contiguous paired control samples from step zero.")
        if self._journal is None:
            self._journal = ArrayJournal(self.root / ".pending" / uuid.uuid4().hex)
        self._journal.append(values, indices)
        self._control_bytes += control_bytes
        self._control_frames += frames

    def prefix(self, name, device):
        self.drain()
        rows = self._journal.read(name) if self._journal is not None else None
        return torch.as_tensor(rows, device=device) if rows is not None else None

    def discard(self):
        """Explicitly abandon the active take, leaving all published takes untouched."""
        from episode_io.journal import sync_directory

        self.drain()
        if self._journal is not None:
            directory = self._journal.directory
            if self._publication_started and not self._published_name():
                state = json.loads((directory / "state.json").read_text())
                publication = state.get("publication")
                if publication is not None:
                    destination = self.root / "takes" / f"demo_{publication['demo_id']}"
                    if destination.exists():
                        saved = json.loads((destination / "simulation/manifest.json").read_text())
                        if saved["recording"]["source_journal"] == directory.name:
                            raise RuntimeError("The take directory was published. Retry export or close for recovery.")
            if directory.exists():
                shutil.rmtree(directory)
            sync_directory(directory.parent)
        self._journal = None
        self._recorder = None
        self._control_bytes = 0
        self._control_frames = 0
        self.has_samples = False
        self._publication_started = False

    def _published_name(self):
        source = self._journal.directory.name
        return next(
            (name for name, take in self._session["takes"].items() if take.get("source_journal") == source), None
        )

    def publish(self, demo_id, success):
        from episode_io.journal import ArrayJournal, sync_directory, write_json
        from episode_io.lerobot import LeRobotWriter

        self.drain()
        if self._journal is None:
            return False
        committed = self._published_name()
        if committed is not None:
            if demo_id is not None and committed != f"demo_{demo_id}":
                raise ValueError("Retry must use the original take identifier.")
            self.discard()
            return True
        state = json.loads((self._journal.directory / "state.json").read_text())
        if not state["streams"]["counts"].get("actions"):
            # An automatic reset followed by close has no new training transition.
            # Exporting that empty take is a no-op, just as for an empty recorder.
            self.discard()
            return False
        publication = state.get("publication")
        if publication is not None:
            if demo_id is not None and demo_id != publication["demo_id"]:
                raise ValueError("Retry must use the original take identifier.")
            demo_id, success = publication["demo_id"], publication["success"]
        if demo_id is None:
            demo_id = self._demo_count
            while f"demo_{demo_id}" in self._session["takes"]:
                demo_id += 1
        if isinstance(demo_id, bool) or not isinstance(demo_id, int) or demo_id < 0:
            raise ValueError("A take identifier must be a nonnegative integer.")
        name = f"demo_{demo_id}"
        if name in self._session["takes"]:
            raise FileExistsError(f"Take {name} has already been published.")
        self._publication_started = True
        if publication is None:
            state["publication"] = {"demo_id": demo_id, "success": success}
        # Retry the directory sync even when metadata replacement previously succeeded.
        write_json(self._journal.directory / "state.json", state)
        destination = self.root / "takes" / name
        header = dict(state["recording"], success=success, source_journal=self._journal.directory.name)
        profile = header["application"]["lerobot"]
        timing = header["timing"]
        stride = timing["physics_steps_per_action"]
        rate = 1.0 / (timing["physics_dt_s"] * stride)
        if abs(rate - round(rate)) > 1e-8:
            raise ValueError("LeRobot requires an integer control rate.")
        if destination.exists():
            # If the directory rename succeeded but session-index publication failed,
            # retry only the latter, and only for this exact accepted journal.
            saved = json.loads((destination / "simulation/manifest.json").read_text())
            if saved["recording"].get("source_journal") != self._journal.directory.name:
                raise FileExistsError(f"An unrelated take already exists at {destination}")
        else:
            with tempfile.TemporaryDirectory(prefix="export-", dir=self.root / ".pending") as staging:
                candidate = Path(staging) / "take"
                writer = LeRobotWriter(
                    candidate,
                    fps=round(rate),
                    stride=stride,
                    task=profile["task"],
                    robot_type=profile["robot_type"],
                    names=profile["names"],
                    aliases=profile.get("aliases"),
                    filenames={"motion": "transforms.parquet", "newton": "checkpoints.parquet"},
                    max_control_bytes=profile.get("max_control_bytes", 64 * 1024 * 1024),
                    max_control_frames=profile.get("max_control_frames", 100_000),
                )
                try:
                    for values, indices in ArrayJournal.blocks(self._journal.directory, state["blocks"]):
                        writer.write(values, indices)
                    shutil.copyfile(self.root / "simulation/scene.usdc", candidate / "simulation/scene.usdc")
                    writer.finish(header, state["streams"])
                finally:
                    writer.close()
                # Export is bounded to one take. Sync its files before making the
                # complete directory visible, then persist the parent rename.
                for path in candidate.rglob("*"):
                    if path.is_file():
                        with path.open("r+b") as source:
                            os.fsync(source.fileno())
                for path in sorted((p for p in candidate.rglob("*") if p.is_dir()), reverse=True):
                    sync_directory(path)
                sync_directory(candidate)
                candidate.rename(destination)
        sync_directory(destination.parent)
        session = dict(self._session, takes=dict(self._session["takes"]))
        session["takes"][name] = {
            "path": f"takes/{name}",
            "success": success,
            "source_journal": self._journal.directory.name,
        }
        write_json(self.root / "session.json", session)
        self._session = session
        self._demo_count += 1
        self.discard()
        return True

    def close(self):
        """Retire I/O while preserving any accepted unpublished journal."""
        if self._closed:
            return
        try:
            self.drain()
        finally:
            self._shutdown()
            if hasattr(self, "_lock"):
                self._lock.release()

    @classmethod
    def recover(cls, directory, journal_id, *, demo_id=None, success=None):
        """Publish a retained take after its recording process has closed.

        Select one journal directory under ``.pending`` explicitly. The session lock
        rejects recovery while its live writer still owns the session. Unacknowledged
        blocks beyond state.json's durable prefix are excluded.
        """
        from episode_io.journal import ArrayJournal, sync_directory

        root = Path(directory)
        if not journal_id or Path(journal_id).name != journal_id or journal_id in (".", ".."):
            raise ValueError("Expected a journal directory name")
        writer = cls()
        writer.root = root
        writer._lock = FileLock(str(root / ".writer.lock"))
        try:
            writer._lock.acquire(timeout=0)
            writer._session = json.loads((root / "session.json").read_text())
            if (writer._session.get("format"), writer._session.get("version")) != ("episode_io.lerobot_session", 1):
                raise ValueError("Unsupported recording session")
            path = root / ".pending" / journal_id
            if not path.resolve().is_relative_to((root / ".pending").resolve()):
                raise ValueError("Invalid journal location")
            if any(take.get("source_journal") == journal_id for take in writer._session["takes"].values()):
                # The index committed before journal cleanup. Never duplicate this take.
                sync_directory(root)
                if path.exists():
                    shutil.rmtree(path)
                sync_directory(path.parent)
                return False
            state = json.loads((path / "state.json").read_text())
            if (state.get("format"), state.get("version")) != ("episode_io.active_take", 1):
                raise ValueError("Unsupported active take")
            writer._journal = ArrayJournal.reopen(path, state["blocks"])
            writer._metadata = {"recording": state["recording"]}
            writer._control_bytes = state["control_bytes"]
            writer._control_frames = state["control_frames"]
            writer.has_samples = True
            return writer.publish(demo_id, success)
        finally:
            writer.close()
