# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Single-episode LeRobot v3 recordings with independently timed, lossless simulation tracks."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

_CONTROL = {"actions": "action", "observation.state": "observation.state"}


def _file_digest(path):
    with Path(path).open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def _column(array):
    flat = pa.array(array.reshape(-1))
    if array.ndim == 1:
        return flat
    return pa.FixedSizeListArray.from_arrays(flat, int(np.prod(array.shape[1:])))


def _numpy(column, shape):
    array = column.combine_chunks()
    if pa.types.is_fixed_size_list(array.type):
        array = array.values
    return array.to_numpy(zero_copy_only=False).reshape(len(column), *shape)


def _check_column(schema, name, layout, *, native=False):
    shape = layout["shape"]
    if not isinstance(shape, list) or any(type(n) is not int or n <= 0 for n in shape):
        raise ValueError(f"Invalid shape for {name}")
    physical = schema.field(name).type
    if pa.types.is_fixed_size_list(physical):
        if not shape or physical.list_size != math.prod(shape):
            raise ValueError(f"Wrong column width for {name}")
        physical = physical.value_type
    elif shape and not (native and shape == [1]):
        raise ValueError(f"Expected an array column for {name}")
    if str(np.dtype(physical.to_pandas_dtype())) != layout["dtype"]:
        raise ValueError(f"Wrong column dtype for {name}")


def _inventory(meta, info, schema, rows):
    features = info["features"]
    if len(schema.names) != len(features) or set(schema.names) != set(features):
        raise ValueError("Native features disagree with the control shard")
    for name, layout in features.items():
        _check_column(schema, name, layout, native=True)
    fields = {}
    for key, name in _CONTROL.items():
        layout = features[name]
        labels = layout["names"]
        if (
            not isinstance(labels, list)
            or not all(isinstance(label, str) for label in labels)
            or layout["shape"] != [len(labels)]
        ):
            raise ValueError(f"Invalid ordered feature names for {name}")
        fields[key] = {**layout, "file": meta["data"], "column": name, "clock": "control", "rows": rows}
    for lane, spec in meta["tracks"].items():
        for name, layout in spec["fields"].items():
            if name in fields or name.split("/")[0] != lane:
                raise ValueError(f"Invalid simulation field {name} in {lane}")
            fields[name] = {
                **layout,
                "file": "simulation/" + spec["file"],
                "column": name,
                "clock": "simulation",
                "track": lane,
                "rows": spec["rows"],
            }
    for name, source in meta["aliases"].items():
        if name in fields or source not in fields or source in meta["aliases"]:
            raise ValueError(f"Invalid alias {name} -> {source}")
        fields[name] = {**fields[source], "alias_of": source}
    if {key: field["rows"] for key, field in fields.items()} != meta["streams"]["counts"]:
        raise ValueError("Recording field counts disagree with the manifest")
    return {
        "version": 1,
        "native": {"file": meta["data"], "rows": rows, "features": features},
        "clocks": {
            "control": {"fps": info["fps"], "stride": meta["stride"], "frame": "frame_index", "seconds": "timestamp"},
            "simulation": {"period_s": meta["streams"]["period_s"], "step": "step", "nanoseconds": "timestamp_ns"},
        },
        "fields": fields,
    }


class LeRobotWriter:
    """Consume blocks from Recorder. The caller supplies control semantics and optional shared fields.

    Each simulation group shares one clock. Groups can start late or skip steps independently.
    The official dataset writer buffers the control episode. Simulation arrays stream by row group.
    """

    def __init__(
        self,
        root,
        *,
        fps,
        stride,
        task,
        robot_type,
        names,
        aliases=None,
        filenames=None,
        max_control_bytes=64 * 1024 * 1024,
        max_control_frames=100_000,
    ):
        if isinstance(max_control_bytes, bool) or not isinstance(max_control_bytes, int) or max_control_bytes <= 0:
            raise ValueError("max_control_bytes must be a positive integer.")
        if isinstance(max_control_frames, bool) or not isinstance(max_control_frames, int) or max_control_frames <= 0:
            raise ValueError("max_control_frames must be a positive integer.")
        self.max_control_frames = max_control_frames
        self.max_control_bytes = max_control_bytes
        self._control_bytes = 0
        self.root = Path(root)
        self.simulation = self.root / "simulation"
        self.simulation.mkdir(parents=True, exist_ok=True)
        self.fps, self.stride = fps, stride
        self.task, self.robot_type, self.names = task, robot_type, names
        self.aliases = aliases or {}
        self.filenames = filenames or {}
        self._writers = {}
        if (
            (self.root / "data").exists()
            or (self.root / "meta").exists()
            or (self.simulation / "manifest.json").exists()
        ):
            raise FileExistsError(f"Refusing to overwrite an existing episode at {self.root}")
        self._dataset = None
        self._count = 0
        self._failed = False
        self._tracks = {}
        self._digests = {key: hashlib.sha256() for key in _CONTROL}

    def _control(self, values, indices):
        from lerobot.datasets.lerobot_dataset import LeRobotDataset

        if not _CONTROL.keys() <= values.keys() or not np.array_equal(indices["actions"], indices["observation.state"]):
            raise ValueError("LeRobot requires paired pre-step observations and actions")
        incoming_bytes = sum(values[key].nbytes for key in _CONTROL)
        if self._control_bytes + incoming_bytes > self.max_control_bytes:
            raise ValueError(f"LeRobot take exceeds max_control_bytes={self.max_control_bytes}")
        if self._count + len(values["actions"]) > self.max_control_frames:
            raise ValueError(f"LeRobot take exceeds max_control_frames={self.max_control_frames}")
        for i, (step, stamp) in enumerate(indices["actions"]):
            frame = self._count + i
            if step != frame * self.stride or stamp != round(frame * 1e9 / self.fps):
                raise ValueError("LeRobot control samples must be contiguous from step zero")
        if self._dataset is None:
            features = {}
            for key, name in _CONTROL.items():
                rows = values[key]
                labels = self.names[name]
                if rows.ndim != 2 or rows.shape[1] != len(labels):
                    raise ValueError(f"Expected one feature name per {name} element")
                features[name] = {"dtype": str(rows.dtype), "shape": rows.shape[1:], "names": labels}
            self._dataset = LeRobotDataset.create(
                "local/episode",
                self.fps,
                features,
                root=self.root / ".training",
                robot_type=self.robot_type,
                use_videos=False,
            )
        for i in range(len(values["actions"])):
            frame = {name: values[key][i] for key, name in _CONTROL.items()}
            self._dataset.add_frame({**frame, "task": self.task})
            self._count += 1
        for key in _CONTROL:
            self._digests[key].update(values[key].tobytes())
        self._control_bytes += incoming_bytes

    def write(self, values, indices):
        """Store control samples once and write the other fields to typed Parquet columns."""
        if self._failed:
            raise RuntimeError("A failed take must be rebuilt in fresh staging.")
        try:
            self._write(values, indices)
        except BaseException:
            self._failed = True
            raise

    def _write(self, values, indices):
        if values.keys() & _CONTROL.keys():
            self._control(values, indices)
        groups = {}
        for key, rows in values.items():
            if key in _CONTROL:
                continue
            if key in self.aliases:
                target = self.aliases[key]
                if (
                    target not in values
                    or not np.array_equal(indices[key], indices[target])
                    or rows.shape != values[target].shape
                    or rows.dtype != values[target].dtype
                    or rows.tobytes() != values[target].tobytes()
                ):
                    raise ValueError(f"Shared fields differ: {key} and {target}")
                continue
            groups.setdefault(key.split("/")[0], {})[key] = rows
        for lane, fields in groups.items():
            clock = indices[next(iter(fields))]
            spec = {key: {"dtype": str(v.dtype), "shape": list(v.shape[1:])} for key, v in fields.items()}
            if any(not np.array_equal(indices[key], clock) for key in fields):
                raise ValueError(f"Separate independently timed fields into distinct groups: {lane}")
            if fields.keys() & {"step", "timestamp_ns"}:
                raise ValueError("Simulation fields may not replace index columns")
            columns = {"step": clock[:, 0], "timestamp_ns": clock[:, 1]}
            columns.update({key: _column(rows) for key, rows in fields.items()})
            table = pa.table(columns).replace_schema_metadata({b"episode_io.fields": json.dumps(spec).encode()})
            if lane not in self._writers:
                filename = self.filenames.get(lane, lane + ".parquet")
                if (
                    Path(filename).name != filename
                    or not filename.endswith(".parquet")
                    or (self.simulation / filename).exists()
                ):
                    raise ValueError(f"Invalid or duplicate track filename: {filename}")
                self._writers[lane] = pq.ParquetWriter(self.simulation / filename, table.schema, compression="zstd")
                self._tracks[lane] = {"file": filename, "fields": spec, "rows": 0}
            track = self._tracks[lane]
            if spec != track["fields"]:
                raise ValueError(f"Changed field layout in {lane}")
            self._writers[lane].write_table(table)
            track["rows"] += len(clock)

    def close(self):
        """Close any incomplete output without publishing a simulation manifest."""
        for writer in self._writers.values():
            writer.close()
        self._writers.clear()
        if self._dataset is not None:
            self._dataset.finalize()
            self._dataset = None

    def finish(self, header, manifest):
        """Verify standard control columns and commit the simulation manifest last."""
        if self._failed:
            raise RuntimeError("A failed take must be rebuilt in fresh staging.")
        if self._dataset is None:
            raise ValueError("No paired control samples were recorded")
        counts = manifest["counts"]
        aliases = {name: source for name, source in self.aliases.items() if name in counts}
        for name, source in aliases.items():
            if counts[name] != counts.get(source):
                raise ValueError(f"Shared fields have different coverage: {name} and {source}")
        self._dataset.save_episode()
        self.close()
        training = self.root / ".training"
        (path,) = (training / "data").rglob("*.parquet")
        controls = pq.read_table(path)
        for key, name in _CONTROL.items():
            rows = _numpy(controls[name], (len(self.names[name]),))
            if hashlib.sha256(rows.tobytes()).digest() != self._digests[key].digest():
                raise ValueError(f"LeRobot serialization changed {name}")
        data = {
            "format": "episode_io.simulation",
            "version": 1,
            "recording": header,
            "streams": manifest,
            "tracks": self._tracks,
            "stride": self.stride,
            "aliases": aliases,
            "data": str(path.relative_to(training)),
            "data_sha256": _file_digest(path),
        }
        info = json.loads((training / "meta/info.json").read_text())
        data["inventory"] = _inventory(data, info, controls.schema, len(controls))
        for name in _CONTROL.values():
            if info["features"][name]["names"] != list(self.names[name]):
                raise ValueError(f"LeRobot serialization changed the ordered names for {name}")
        for child in ("data", "meta"):
            (training / child).rename(self.root / child)
        training.rmdir()
        pending = self.simulation / ".manifest.tmp"
        pending.write_text(json.dumps(data, indent=2) + "\n")
        pending.rename(self.simulation / "manifest.json")


class _Track:
    """Read one bounded Parquet row group at a time, independent of the other tracks."""

    def __init__(self, path, spec, period_s):
        self.file = pq.ParquetFile(path)
        try:
            sizes = [self.file.metadata.row_group(i).num_rows for i in range(self.file.num_row_groups)]
            self.offsets = np.cumsum([0, *sizes])
            if self.offsets[-1] != spec["rows"]:
                raise ValueError(f"Truncated simulation track {path}")
            schema = self.file.schema_arrow
            fields = spec["fields"]
            if (
                schema.names != ["step", "timestamp_ns", *fields]
                or json.loads((schema.metadata or {}).get(b"episode_io.fields", b"null")) != fields
            ):
                raise ValueError(f"Simulation column layout disagrees with {path}")
            for name, layout in fields.items():
                _check_column(schema, name, layout)
            for name in ("step", "timestamp_ns"):
                if schema.field(name).type != pa.int64():
                    raise ValueError(f"Invalid clock column {name} in {path}")
            clock = self.file.read(columns=["step", "timestamp_ns"])
            steps = clock["step"].to_numpy()
            if (
                clock["step"].null_count
                or clock["timestamp_ns"].null_count
                or np.any(steps < 0)
                or np.any(steps[1:] <= steps[:-1])
                or not np.array_equal(
                    clock["timestamp_ns"].to_numpy(), np.rint(steps * period_s * 1e9).astype(np.int64)
                )
            ):
                raise ValueError(f"Invalid simulation clock in {path}")
            self.steps = steps
            self.steps.flags.writeable = False
        except BaseException:
            self.file.close()
            raise
        self.spec = spec
        self.period_s = period_s
        self._cache = None

    def block(self, index):
        cached = self._cache
        if cached is not None and cached[0] == index:
            return cached[1]
        table = self.file.read_row_group(index)
        result = {}
        for name, layout in self.spec["fields"].items():
            rows = _numpy(table[name], layout["shape"])
            if str(rows.dtype) != layout["dtype"]:
                raise ValueError(f"Wrong dtype for {name}")
            result[name] = rows
        steps = table["step"].to_numpy()
        stamps = table["timestamp_ns"].to_numpy()
        if not np.array_equal(stamps, np.rint(steps * self.period_s * 1e9).astype(np.int64)):
            raise ValueError("Step and timestamp disagree")
        result["step"] = steps
        self._cache = (index, result)
        return result

    def position(self, row):
        if row < 0 or row >= self.offsets[-1]:
            raise IndexError(row)
        group = int(self.offsets.searchsorted(row, side="right") - 1)
        return group, row - self.offsets[group]


class _Field:
    """A time-major tensor backed by a Parquet column."""

    def __init__(self, track, name):
        self.track, self.name = track, name
        self.shape = (track.spec["rows"], *track.spec["fields"][name]["shape"])

    def __len__(self):
        return self.shape[0]

    def __getitem__(self, row):
        if isinstance(row, tuple):
            first, *rest = row
            selected = self[first]
            return selected[(slice(None), *rest)] if isinstance(first, slice) else selected[tuple(rest)]
        if isinstance(row, slice):
            begin, end, stride = row.indices(len(self))
            if stride != 1:
                raise ValueError("Only contiguous row slices are supported")
            if begin == 0 and end == len(self):
                # Project only the requested column, e.g. timestamps during visual startup.
                column = self.track.file.read(columns=[self.name])[self.name]
                return _numpy(column, self.shape[1:])
            pieces = []
            while begin < end:
                group, offset = self.track.position(begin)
                chunk = self.track.block(group)[self.name][offset : offset + end - begin]
                pieces.append(chunk)
                begin += len(chunk)
            if not pieces:
                return np.empty((0, *self.shape[1:]), dtype=self.track.spec["fields"][self.name]["dtype"])
            return np.concatenate(pieces)
        group, offset = self.track.position(row)
        # Arrow buffers may be immutable. Return an owned row for simulation tensor bridges.
        return self.track.block(group)[self.name][offset].copy()


class LeRobotEpisode:
    """Read one local v3 control shard and its simulation extension. No training stack is required."""

    def __init__(self, root):
        self.root = Path(root)
        directory = self.root / "simulation"
        meta = json.loads((directory / "manifest.json").read_text())
        if (meta["format"], meta["version"]) != ("episode_io.simulation", 1):
            raise ValueError("Unsupported simulation manifest")
        self.header = meta.get("recording", {})
        self.manifest = meta["streams"]
        self.stride = meta["stride"]
        self.toc = meta["tracks"]
        self._tracks = []
        self._fields = {}
        info = json.loads((self.root / "meta/info.json").read_text())
        if info["codebase_version"] != "v3.0" or info["total_episodes"] != 1:
            raise ValueError("Expected a single LeRobot v3.0 episode")
        if not np.isclose(info["fps"] * self.stride * self.manifest["period_s"], 1, rtol=0, atol=1e-10):
            raise ValueError("LeRobot and simulation clocks disagree")
        if (
            self.manifest["version"] != 1
            or type(self.stride) is not int
            or self.stride < 1
            or info["fps"] <= 0
            or self.manifest["period_s"] <= 0
        ):
            raise ValueError("Unsupported timeline")
        path = (self.root / meta["data"]).resolve()
        if not path.is_relative_to((self.root / "data").resolve()):
            raise ValueError("Invalid LeRobot control path")
        if _file_digest(path) != meta["data_sha256"]:
            raise ValueError("LeRobot control file differs from the recorded episode")
        table = pq.read_table(path)
        if table.schema.field("frame_index").type != pa.int64() or not pa.types.is_floating(
            table.schema.field("timestamp").type
        ):
            raise ValueError("Invalid LeRobot clock column types")
        if len(table) != info["total_frames"] or not np.array_equal(
            table["frame_index"].to_numpy(), np.arange(len(table))
        ):
            raise ValueError("Invalid LeRobot frame order")
        stamps = table["timestamp"].to_numpy()
        if not np.array_equal(stamps, (np.arange(len(table)) / info["fps"]).astype(stamps.dtype)):
            raise ValueError("Invalid LeRobot frame timestamps")
        self.inventory = _inventory(meta, info, table.schema, len(table))
        if self.inventory != meta.get("inventory"):
            raise ValueError("Storage inventory disagrees with the recording")
        for key, name in _CONTROL.items():
            dtype = table[name].type
            width = dtype.list_size if pa.types.is_fixed_size_list(dtype) else 1
            self._fields[key] = _numpy(table[name], (width,))
        self._control_steps = np.arange(len(table), dtype=np.int64) * self.stride
        self._control_steps.flags.writeable = False
        try:
            files = set()
            for spec in self.toc.values():
                if Path(spec["file"]).name != spec["file"] or spec["file"] in files:
                    raise ValueError("Invalid track path")
                files.add(spec["file"])
                track = _Track(directory / spec["file"], spec, self.manifest["period_s"])
                self._tracks.append(track)
                for name in spec["fields"]:
                    self._fields[name] = _Field(track, name)
            for name, source in meta["aliases"].items():
                self._fields[name] = self._fields[source]
        except BaseException:
            self.close()
            raise

    def __contains__(self, name):
        return name in self._fields or name in self.toc

    def __getitem__(self, name):
        if name in self._fields:
            return self._fields[name]
        if name not in self.toc:
            raise KeyError(name)
        prefix = name + "/"
        return {k[len(prefix) :]: v for k, v in self._fields.items() if k.startswith(prefix)}

    def step_indices(self, name):
        """Return the actual physics steps for a logical field (including aliases), in row order."""
        field = self._fields[name]
        return field.track.steps if isinstance(field, _Field) else self._control_steps

    def row(self, name, *, step=None, timestamp_ns=None):
        """Locate an exact sample without replaying any preceding frames."""
        if (step is None) == (timestamp_ns is None):
            raise ValueError("Supply exactly one step or timestamp_ns")
        if timestamp_ns is not None:
            period = self.manifest["period_s"]
            step = round(timestamp_ns / (period * 1e9))
            if round(step * period * 1e9) != timestamp_ns:
                raise KeyError(timestamp_ns)
        steps = self.step_indices(name)
        index = int(steps.searchsorted(step))
        if index < len(steps) and steps[index] == step:
            return index
        raise KeyError(step)

    def read(self, name, **selection):
        return self._fields[name][self.row(name, **selection)]

    def close(self):
        for track in self._tracks:
            track.file.close()
