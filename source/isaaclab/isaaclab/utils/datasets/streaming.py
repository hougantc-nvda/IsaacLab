# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Bounded asynchronous GPU-to-host transfers for single-world episode writers."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from typing import Protocol

import torch


class TimedRecorder(Protocol):
    """Application encoder contract; arrays must be consumed before ``write`` returns."""

    def write(self, fields, steps, **sink_options) -> None: ...

    def manifest(self) -> dict: ...


class StreamingDatasetWriter(ABC):
    """Reusable asynchronous transport for single-world streaming storage.

    This is the complete contract between :class:`~isaaclab.managers.RecorderManager`
    and streaming storage. Concrete storage implements :meth:`prefix`, :meth:`discard`
    and :meth:`publish` below, plus the ``create``, ``add_env_args``, ``flush`` and
    ``close`` methods every dataset file handler has. These operations run on the
    application thread after :meth:`drain`. The worker alone calls ``_write_values``
    or ``_write_indexed`` and ``flush`` during capture. No method assumes HDF5 storage.
    ``close`` must call ``_shutdown`` before releasing storage, even after failure.
    """

    chunk_steps: int = 100
    """Physics steps buffered on the device before a block moves to the writer. Override in a subclass."""

    requires_index: bool = False
    """Whether this storage accepts only indexed samples, and so needs a ``stream_recorder_factory``."""

    def __init__(self):
        super().__init__()
        self._worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="episode-writer")
        self._pending = deque()
        self._available = []
        self._error = None
        self._closed = False
        self.has_samples = False
        self._adapter_factory = None
        self._recorder: TimedRecorder | None = None
        self._demo_count = 0

    def configure_adapter(self, factory, period_s: float, task: str):
        """Bind an application-supplied recorder factory without importing its SDK."""
        self._adapter_factory = lambda: factory(
            episode_id=str(self._demo_count), task=task, sink=self._write_indexed, period_s=period_s
        )

    def submit(self, fields: dict[str, torch.Tensor], compress: bool, steps=None):
        """Take ownership before the recorder reuses its buffers. Apply backpressure at two blocks."""
        self._check_open()
        if not fields:
            return
        if len(self._pending) >= 2:
            self._wait_oldest()
        buffers = self._available.pop() if self._available else {}
        host = {}
        devices = set()
        for key, value in fields.items():
            buffer = buffers.get(key)
            if (
                buffer is None
                or buffer.dtype != value.dtype
                or buffer.shape[1:] != value.shape[1:]
                or buffer.shape[0] < value.shape[0]
                or buffer.is_pinned() != value.is_cuda
            ):
                buffer = torch.empty(value.shape, dtype=value.dtype, device="cpu", pin_memory=value.is_cuda)
            buffers[key] = buffer
            host[key] = buffer[: len(value)]
            host[key].copy_(value.detach(), non_blocking=value.is_cuda)
            if value.is_cuda:
                devices.add(value.device)
        events = [torch.cuda.current_stream(device).record_event() for device in devices]
        # Only the completed worker releases a slot. Views passed to adapters never
        # outlive that call, and a short tail does not shrink the next full block.
        # Buffers of fields absent from this block stay in the slot for their next appearance.
        future = self._worker.submit(self._append, host, events, compress, steps)
        self._pending.append((future, buffers))
        self.has_samples = True

    def _append(self, host, events, compress, steps):
        try:
            for event in events:
                event.synchronize()
            self._check_open()
            values = {name: x.numpy() for name, x in host.items()}
            if self._adapter_factory is not None:
                if self._recorder is None:
                    self._recorder = self._adapter_factory()
                self._recorder.write(values, steps, compress=compress)
            else:
                self._write_values(values, compress)
            self.flush()
        except BaseException as exc:
            self._error = exc
            raise

    def _check_open(self):
        if self._closed:
            raise RuntimeError("The recording writer is closed.")
        if self._error is not None:
            raise self._error

    def _wait_oldest(self):
        future, buffers = self._pending.popleft()
        try:
            future.result()
        except BaseException as exc:
            self._error = exc
            raise
        finally:
            self._available.append(buffers)

    def drain(self):
        """Join outstanding transfers and propagate any I/O failure to the caller."""
        while self._pending:
            self._wait_oldest()
        if self._error is not None:
            raise self._error

    def _shutdown(self):
        """Retire all queued work before storage closes, even after the first failure."""
        self._worker.shutdown(wait=True)
        self._pending.clear()
        self._available.clear()
        self._closed = True

    @abstractmethod
    def prefix(self, name: str, device: torch.device) -> torch.Tensor | None:
        """Return the samples of one field already handed to storage for the unpublished episode.

        Returns:
            The time-major samples on ``device``, or None if storage holds none for this field.
        """

    @abstractmethod
    def discard(self) -> None:
        """Drop the unpublished episode. Published episodes are untouched."""

    @abstractmethod
    def publish(self, demo_id: int | None, success: bool | None) -> bool:
        """Make the unpublished episode visible as one completed demo.

        Args:
            demo_id: Identifier of the demo, or None for the next free one.
            success: Success flag of the episode, or None if it was never set.

        Returns:
            True if a demo was published. False if storage had nothing worth publishing,
            in which case the episode is not counted as exported.
        """

    def _write_values(self, values, compress):
        """Persist unindexed arrays synchronously on the writer thread."""
        raise NotImplementedError("This storage writer requires indexed samples.")

    def _write_indexed(self, values, indices, *, compress):
        """Persist arrays and int64 (step, nanoseconds) indices on the writer thread."""
        raise NotImplementedError("This storage writer does not support indexed samples.")
