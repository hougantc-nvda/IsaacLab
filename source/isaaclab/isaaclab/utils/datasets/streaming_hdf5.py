# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Bounded, single-environment HDF5 streaming for RecorderManager."""

from __future__ import annotations

import json
import os

import torch

from .hdf5_dataset_file_handler import HDF5DatasetFileHandler, longest_field_length
from .streaming import StreamingDatasetWriter


class StreamingHDF5DatasetFileHandler(StreamingDatasetWriter, HDF5DatasetFileHandler):
    """Append independent, time-chunked fields to an unpublished episode.

    One worker owns compression and file writes. Only a completed export publishes a
    demo under /data. The caller must drain before accessing the file on its thread.

    Until then the episode lives in the top-level ``_pending`` group, with its sample
    indices in ``_pending_timeline``. Closing keeps both. :meth:`recover` publishes
    complete pending blocks and refuses a file interrupted during a mutation.
    """

    create_mode = "x"

    def _append(self, host, events, compress, steps):
        super()._append(host, events, compress, steps)
        try:
            self._finish_write()
        except BaseException as exc:
            self._error = exc
            raise

    def _check_pending_write(self):
        operation = self._hdf5_file_stream.attrs.get("_stream_write_in_progress")
        if operation is not None:
            raise RuntimeError(f"Interrupted HDF5 stream {operation}; inspect the file before recovery.")

    def _begin_write(self, operation):
        self._check_pending_write()
        file = self._hdf5_file_stream
        file.attrs["_stream_write_in_progress"] = operation
        file.flush()
        os.fsync(file.id.get_vfd_handle())

    def _finish_write(self):
        file = self._hdf5_file_stream
        file.flush()
        os.fsync(file.id.get_vfd_handle())
        if "_stream_write_in_progress" in file.attrs:
            del file.attrs["_stream_write_in_progress"]
            file.flush()
            os.fsync(file.id.get_vfd_handle())

    def _episode_sample_count(self, group) -> int:
        """Count control samples, or the longest field of an episode recorded without actions."""
        return len(group["actions"]) if "actions" in group else longest_field_length(group)

    def flush(self):
        """Flush the file, first recording which indexed samples the pending episode holds."""
        pending = self._hdf5_file_stream.get("_pending") if self._hdf5_file_stream is not None else None
        if pending is not None and self._recorder is not None:
            pending.attrs["stream_manifest"] = json.dumps(self._recorder.manifest(), separators=(",", ":"))
        super().flush()

    def _write_indexed(self, values, indices, *, compress):
        file = self._hdf5_file_stream
        if "_pending_timeline" in file and "_pending" not in file:
            raise RuntimeError("Unpublished HDF5 timeline has no matching payload.")
        self._check_layouts(file.get("_pending_timeline"), indices)
        self._write_values(values, compress)
        # Keep timing out of the legacy episode payload and its tensor TOC.
        self._append_rows(self._hdf5_file_stream.require_group("_pending_timeline"), indices, True)

    def _write_values(self, values, compress):
        self._check_layouts(self._hdf5_file_stream.get("_pending"), values)
        self._begin_write("append")
        group = self._hdf5_file_stream.require_group("_pending")
        self._append_rows(group, values, compress)

    @staticmethod
    def _check_layouts(group, values):
        if group is None:
            return
        for name, rows in values.items():
            field = group.get(name)
            if field is not None and (
                not hasattr(field, "shape") or rows.shape[1:] != field.shape[1:] or rows.dtype != field.dtype
            ):
                raise ValueError(f"Stream layout changed for {name}")

    def _append_rows(self, group, values, compress):
        for name, rows in values.items():
            if name not in group:
                self._create(group, name, rows, compress)
            field = group[name]
            if rows.shape[1:] != field.shape[1:] or rows.dtype != field.dtype:
                raise ValueError(f"Stream layout changed for {name}")
            start = len(field)
            field.resize(start + len(rows), axis=0)
            field[start:] = rows

    def _create(self, group, name, rows, compress):
        options = {"compression": "gzip", "compression_opts": 2} if compress else {}
        # Keep a whole frame together and bound the amount inflated by a random seek.
        count = max(1, min(len(rows), self.chunk_steps, (256 * 1024) // max(1, rows[0].nbytes)))
        shape = rows.shape[1:]
        # Some initial-state tensors have a zero-length axis (for example a body with no joints).
        chunks = (count, *(max(1, n) for n in shape))
        limits = (None, *(n or None for n in shape))
        group.create_dataset(name, shape=(0, *shape), maxshape=limits, chunks=chunks, dtype=rows.dtype, **options)

    def prefix(self, name: str, device: torch.device):
        """Materialize a field only on explicit RecorderManager.get_episode()."""
        self.drain()
        field = self._hdf5_file_stream.get(f"_pending/{name}")
        return torch.as_tensor(field[:], device=device) if field is not None else None

    def discard(self):
        """Discard an unexported episode on explicit recorder reset."""
        self.drain()
        if self.has_samples:
            file = self._hdf5_file_stream
            self._begin_write("discard")
            for name in ("_pending", "_pending_timeline"):
                if name in file:
                    del file[name]
            self._finish_write()
            self._recorder = None
            self.has_samples = False

    def publish(self, demo_id: int | None, success: bool | None) -> bool:
        """Finalize metadata and make the entire demo visible at once."""
        self.drain()
        self._check_pending_write()
        file = self._hdf5_file_stream
        if "_pending" not in file:
            if "_pending_timeline" in file:
                raise RuntimeError("Unpublished HDF5 timeline has no matching payload.")
            return False
        if demo_id is None:
            demo_id = self._demo_count
            while f"demo_{demo_id}" in self._hdf5_data_group:
                demo_id += 1
        if isinstance(demo_id, bool) or not isinstance(demo_id, int) or demo_id < 0:
            raise ValueError("A demo identifier must be a nonnegative integer.")
        timeline = f"timelines/demo_{demo_id}"
        if f"demo_{demo_id}" in self._hdf5_data_group or timeline in file:
            raise FileExistsError(f"Demo {demo_id} has already been published.")
        group = file["_pending"]
        count = self._episode_sample_count(group)
        group.attrs["num_samples"] = count
        if success is not None:
            group.attrs["success"] = success
        elif "success" in group.attrs:
            del group.attrs["success"]
        self.flush()
        self._write_episode_toc(group)
        self._begin_write("publication")
        try:
            if "_pending_timeline" in file:
                file.move("_pending_timeline", timeline)
            file.move("_pending", f"data/demo_{demo_id}")
        except BaseException:
            if "_pending" in file:
                # The payload is still unpublished. Restore the matching pending timeline.
                if timeline in file:
                    file.move(timeline, "_pending_timeline")
                self._finish_write()
            raise
        try:
            self._hdf5_data_group.attrs["total"] += count
            self._finish_write()
        except BaseException as exc:
            # The payload has moved. Retire this writer rather than reusing its old recorder.
            self._error = exc
            raise
        self._recorder = None
        self._demo_count += 1
        self.has_samples = False
        return True

    @classmethod
    def recover(cls, file_path: str, *, demo_id: int | None = None, success: bool | None = None) -> bool:
        """Publish the episode that a closed or interrupted recording left unpublished.

        Args:
            file_path: The dataset file. No other writer may have it open.
            demo_id: Identifier of the recovered demo, or None for the next free one.
            success: Success flag to store with the recovered demo, if known.

        Returns:
            True if an episode was published, False if the file holds no unpublished episode.
        """
        handler = cls()
        try:
            handler.open(file_path, "r+")
            handler._check_pending_write()
            file = handler._hdf5_file_stream
            if "_pending" in file and "_pending_timeline" not in file and "stream_manifest" in file["_pending"].attrs:
                raise ValueError("Indexed pending HDF5 payload has no matching timeline.")
            if "_pending" in file and "_pending_timeline" in file:
                payload, timeline = file["_pending"], file["_pending_timeline"]
                sizes = {}

                def check_field(name, field):
                    if hasattr(field, "shape"):
                        index = timeline.get(name)
                        if index is None or getattr(index, "shape", None) != (len(field), 2) or index.dtype != "int64":
                            raise ValueError(f"Invalid pending HDF5 timeline for {name}")
                        sizes[name] = len(field)

                payload.visititems(check_field)
                manifest = json.loads(payload.attrs["stream_manifest"])
                if "counts" in manifest and manifest["counts"] != sizes:
                    raise ValueError("Pending HDF5 field lengths disagree with the stream manifest.")
            return handler.publish(demo_id, success)
        finally:
            handler.close()

    def close(self):
        """Close without publishing or deleting the recoverable pending episode.

        Only an explicit ``discard()`` removes pending samples. A failed writer is
        terminal; inspect the pending group before choosing recovery or deletion.
        """
        if self._closed:
            return
        try:
            if self._hdf5_file_stream is not None:
                self.drain()
        finally:
            self._shutdown()
            super().close()
