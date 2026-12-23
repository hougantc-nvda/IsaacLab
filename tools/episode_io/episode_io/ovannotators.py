# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Translate native arrays to ovannotators without exposing its types to producers or storage."""

from dataclasses import asdict
from importlib.metadata import version

import numpy as np
from ovannotators import EpisodeEnvelope, NamedTensor, SampleEnvelope, StreamDescriptor


class OvannotatorsAdapter:
    """Build one source-timed sample per observed step in a block, preserving all original dtypes.

    A step split across two blocks can have two partial samples with distinct IDs. Each field
    appears at most once at that step. The episode descriptor is sealed after late streams arrive.
    """

    def __init__(self, *, episode_id: str, task: str, embodiment: str = "unspecified", policy_fields=()):
        self.episode_id = episode_id
        self.task = task
        self.embodiment = embodiment
        self.policy_fields = frozenset(policy_fields)
        self._streams = {}
        self._sample_id = 0

    def encode(self, fields, steps, period_s):
        """Pass the actual payload and clocks through public ovannotators sample contracts."""
        by_step = {}
        for name, rows in fields.items():
            policy = name in self.policy_fields
            descriptor = StreamDescriptor(
                name,
                "action" if policy else "tensor",
                "simulation",
                None,
                str(rows.dtype),
                rows.shape[1:],
                required=False,
            )
            if self._streams.setdefault(name, descriptor) != descriptor:
                raise ValueError(f"Stream layout changed for {name}")
            for tick, row in zip(steps[name], rows, strict=True):
                observations, signals = by_step.setdefault(tick, ({}, {}))
                (signals if policy else observations)[name] = NamedTensor(row)

        values = {key: [] for key in fields}
        indices = {key: [] for key in fields}
        for tick, (observations, signals) in sorted(by_step.items()):
            sample = SampleEnvelope(
                episode_id=self.episode_id,
                sample_id=str(self._sample_id),
                frame_id=tick,
                timestamp_ns=round(tick * period_s * 1e9),
                observations=observations,
                policy_signals=signals,
            )
            self._sample_id += 1
            for tensors in (sample.observations, sample.policy_signals):
                for name, tensor in tensors.items():
                    values[name].append(tensor.data)
                    indices[name].append((sample.frame_id, sample.timestamp_ns))
        return (
            {name: np.stack(rows) for name, rows in values.items()},
            {name: np.asarray(rows, dtype=np.int64) for name, rows in indices.items()},
        )

    def manifest(self):
        """Return JSON-compatible schema and provenance. No package is needed to decode the tensors."""
        episode = EpisodeEnvelope(
            dataset_id="recording",
            sequence_id=self.episode_id,
            episode_id=self.episode_id,
            task=self.task,
            embodiment=self.embodiment,
            source_clock="simulation",
            source_origin_ns=0,
            nominal_rate_hz=None,
            streams=tuple(self._streams.values()),
            provenance={"ovannotators": version("ovannotators")},
        )
        return {"name": "ovannotators", "episode": asdict(episode)}
