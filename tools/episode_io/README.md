# Timed episode recording

This library accepts time-major NumPy arrays. Each field has its own source steps and may start late or skip steps. Step zero is the initial state. The caller supplies a constant step duration in seconds. The recorder sends a bounded block to a callable that owns persistence. Nothing in the core imports a simulator, a physics backend, HDF5 or ovannotators.

Install the generic encoder and HDF5 reader from the Isaac Lab checkout with `uv pip install -e 'tools/episode_io[hdf5]'`. LeRobot recording additionally needs `uv pip install -e 'tools/episode_io[lerobot]'` in a compatible environment. Use `uv run --no-sync` after this optional installation; it is not a root workspace dependency. Core Isaac Lab does not import this package. The default HDF5 motion recorder requires neither this package nor ovannotators. The optional `ovannotators` adapter remains available to applications that already use that SDK; it is not required by the examples below.

## Layers and current support

The integration is built into and on top of Isaac Lab:

- `episode_io` is the simulator-independent timed-array library and its optional storage adapters.
- `isaaclab.managers.RecorderManager` owns capture, buffering, clocks and asynchronous storage.
- `isaaclab_ov.motion_recording` captures a rigid scene and poses; `RigidMotionPlayback` seeks and renders those poses without starting physics.
- `isaaclab_newton.recorders.NewtonCheckpointRecorder` captures solver state. The application must separately restore its controllers, sensors and clocks before continuing.
- The Newton visualizer's Load Take control scrubs a take's checkpoints in a running scene and resumes physics from the selected one. The motion editor is a separate consumer and is not included here.

The streaming adapters and rigid-motion integration currently support one environment. Physics-tick capture requires a manager-based RL environment invoking `record_post_physics_decimation_step()` after each Lab physics step; physics-owned multi-step decimation and the base `ManagerBasedEnv` loop are not supported by this integration. Pose playback does not prove that re-simulating the recorded actions will produce the same motion.

### Newton checkpoint compatibility

Physics resume uses Isaac Lab's `MuJoCoWarpCheckpoint` adapter with the repository's **unmodified** Newton dependency (`7fe30483f6136c5dcc8065f70ff6585f8e09a5d4`). No dependency patch, fork, or upgrade is required. The adapter calls the existing MuJoCo Warp `get_state` / `set_state` APIs and restores Newton state and control arrays in place.

Supported checkpoints are awake rigid MuJoCo Warp simulations with per-step input synchronization. CPU MuJoCo, sleeping, particles and runtime model changes are rejected or outside this contract. The v1 checkpoint format remains readable. These checkpoints are runtime-specific; they are not a portable simulation save file.

The application must match the model, runtime, timestep and device configuration and validate continuation. Matching metadata does not guarantee bit-identical results across GPUs. Native checkpoint overflow flags cover the latest MuJoCo Warp solve only; the recording application must also monitor Newton collision and solver capacities on **every substep**. Enable the existing `MJWarpOverflowMonitorCfg(interval=1, action="raise")` for this purpose. It cannot retroactively certify older recordings.

### Inspect, scrub and resume a take

Record a take by adding the motion and `NewtonCheckpointRecorder` terms to the task's recorder configuration. Inspect and verify it without starting physics:

```bash
uv run --no-sync python scripts/tools/play_rigid_motion.py take --info
uv run --no-sync python scripts/tools/play_rigid_motion.py take --verify
```

For interactive scrubbing of the recorded poses, construct `RigidMotionPlayback(directory)`, call `seek(seconds)` or `seek(step=tick)`, and render selected cameras. A seek changes the displayed recorded pose. Changing playback speed does not change the recorded simulation timestep or create a physically validated edit.

To continue physics from a recorded tick, run the task the take was recorded from with one environment in the Newton visualizer and use Load Take: the Frame slider restores a tick's checkpoint in place and Resume Simulation continues from it. Outside the window, `NewtonCheckpointRecorder.restore(episode, tick)` does the same. Either way the application restores its own controllers, sensors and clocks, and supplies the following commands.

## Standalone producer

```python
import numpy as np
from episode_io import NumpyAdapter, Recorder


def consume(fields, indices):
    for name, values in fields.items():
        print(name, values.shape, indices[name].tolist())


adapter = NumpyAdapter(episode_id="demo", task="example")
recorder = Recorder(adapter, consume, period_s=0.002)
recorder.write(
    {"state": np.arange(4), "touch": np.array([42], dtype=np.uint8)},
    {"state": [0, 1, 2, 3], "touch": [2]},
)
```

Each index has two signed 64-bit columns, step and simulation nanoseconds. The consumer receives one touch sample at step 2, or 4,000,000 ns. Each channel needs at most one value per step. A new recorder starts a new episode. Replace the adapter to change sample representation, or replace the consumer to change storage.

## IsaacLab integration

Use `motion_recording_cfg(output, stream_adapter=NumpyAdapter, ...)` to index the asynchronous motion recorder. The integration counts completed physics ticks, copies device buffers and runs the encoder on the background writer. Applications configuring `RecorderManagerBaseCfg` directly inject `stream_recorder_factory=RecorderFactory(...)`; core code uses its documented call/write/manifest contract. The application chooses policy field names. The selected storage writer publishes the samples.

The HDF5 handler preserves the existing payload under `/data/demo_N` and includes an optional versioned `stream_manifest` attribute. Field indices live under `/timelines/demo_N` with matching names. The TOC reports payload sizes without timeline or file overhead. The scene remains a sibling USD file. Existing files without a stream manifest still work with the original motion player.

```python
import h5py
from episode_io.hdf5 import IndexedEpisode

with h5py.File("episodes.hdf5", "r") as file:
    episode = IndexedEpisode(file["data/demo_0"])
    print(episode.manifest["counts"])
    command = episode.read("actions", step=1865)
    same_command = episode.read("actions", timestamp_ns=3_730_000_000)
```

Both lookups require an exact sample. Missing rows raise `KeyError`. A physics integration remains responsible for validating the model, solver, controller state and control boundary before restoring.


## LeRobot v3 with simulation data

The `lerobot` extra uses LeRobot 0.7.1. A recording session contains independently readable, camera-free takes under `takes/demo_N`, each with one standard control data file. A versioned `session.json` lists completed takes. The session root must be new; existing recordings are never overwritten. The application provides a pre-step recorder term called `observation.state` alongside the existing `actions` field. Supply one name per vector element in recorded order. Both fields must arrive together at a fixed integer control rate starting at step zero.

```python
from isaaclab.managers import RecorderTerm, RecorderTermCfg
from isaaclab.utils import configclass
from isaaclab_ov.motion_playback import RigidMotionPlayback
from isaaclab_ov.motion_recording import MotionRecordingCfg, motion_recording_cfg

# Single-environment task with one action and an articulation named "robot".
state_descriptor = {
    "stream": "joint_position",
    "cadence": "pre_step",
    "fields": [{"name": "observation.state", "shape": [1], "dtype": "float32"}],
}


class JointState(RecorderTerm):
    def record_pre_step(self):
        return "observation.state", self._env.scene["robot"].data.joint_pos[:, :1].float()

    def recording_descriptor(self):
        return state_descriptor


@configclass
class TaskRecordingCfg(MotionRecordingCfg):
    record_state = RecorderTermCfg(class_type=JointState)


cfg = motion_recording_cfg(
    output,
    storage="lerobot",
    cfg_type=TaskRecordingCfg,
    enabled_terms=("record_motion", "record_actions", "record_state"),
    application_metadata={
        "controller": "position-v1",
        "lerobot": {
            "task": "Move the joint",
            "robot_type": "single_joint",
            "names": {"action": ["target_position"], "observation.state": ["joint_position"]},
        },
    },
)
```

Assign `cfg` to the task's recorder configuration before constructing the environment (`output` is a new `Path`). The application chooses the terms; omitting `enabled_terms` selects all terms on `cfg_type`. For poses alone, use the default HDF5 storage and `enabled_terms=("record_motion",)`. Neither motion-only recording nor visual playback needs Newton. An optional `stream_adapter` selects the asynchronous sample adapter, not the terms.

At first reset the motion recorder writes `serialization.version = 1` and `serialization.terms` in the header. Keys are active term names: a disabled term is absent; an active term returning `None` is present as `null`. These are logical declarations, not file layouts. Motion and Newton terms declare their stream, reset-plus-every-physics-tick cadence and ordered field names, dtypes and per-environment row shapes. When the application selects a Newton checkpoint term, the backend supplies the live solver and complete field set; the application does not choose individual checkpoint fields.

The factory only builds configuration; the writer reserves output when recording starts. Normal environment resets and close export the current take by default. Calling `recorder_manager.reset()` directly is an explicit discard; call `export_episodes()` first to retain it. After export, the consuming application can require a compatible take:

```python
with RigidMotionPlayback(
    output,
    expected_application_metadata={"controller": "position-v1"},
    expected_terms={"record_state": state_descriptor},
    expected_action_names=("target_position",),
) as playback:
    playback.seek(step=0)
```

Playback checks these requirements after opening the take but before applying overlays, calling `configure_scene` or populating the backend. Each requested top-level metadata value and each requested descriptor must match exactly; extra recorded entries are allowed. Requiring `None` does not match a missing term. Action labels must match in order and width, using native LeRobot labels or HDF5 header `application.lerobot.names.action`. Ordinary visual playback of HDF5 takes needs no descriptors. Comparing settings does not restore counters, commands, controllers, sensors or policy memory.

The writer journals array blocks on disk while recording and builds the standard dataset during export. A take becomes visible only after its complete directory and session index are published. The official LeRobot exporter buffers control rows: `application.lerobot.max_control_bytes` defaults to 64 MiB and `max_control_frames` to 100,000. Exceeding either limit fails explicitly before accepting that block. Export needs additional Python/library memory; these limits bound input size, not total process RSS. Choose shorter takes when needed.

After an I/O failure, the writer is terminal. `close()` waits for transfers and preserves completed journal blocks; queued or partially written blocks are not promised durable. A publication failure can be retried before close. To recover after the writer closes, select a journal directory in `.pending` and call:

```python
from isaaclab_ov.lerobot_stream import LeRobotMotionStream

LeRobotMotionStream.recover(output, journal_id="<directory name under .pending>")
```

Recovery acquires the session writer lock, reads only the acknowledged journal prefix, and publishes a new take. A live writer prevents concurrent recovery. It does not advance physics or fabricate missing samples. The lower-level `LeRobotWriter` builds one dataset at a caller-owned staging path; use the session integration for atomic publication and recovery.

Standard LeRobot readers need only the usual dataset dependencies. They read `data/` and `meta/` directly.

```python
from episode_io.journal import resolve_take
from lerobot.datasets.lerobot_dataset import LeRobotDataset

dataset = LeRobotDataset("local/episode", root=resolve_take(output, "demo_0"))
sample = dataset[0]
```

Each take's optional `simulation/` folder contains the USD scene, independently indexed Parquet tracks and a versioned `manifest.json` published last. The manifest lists the recorded fields, counts, aliases and the checksum of the standard control file. The extra final physics state has no subsequent command. Use the `parquet` extra for `episode_io.lerobot.LeRobotEpisode` or pass the dataset directory to `RigidMotionPlayback` in an OVStage environment. Neither path requires HDF5. For exact action precision, use `episode.read("actions", step=physics_tick)` at a control boundary. The standard tensor readers can cast float64 vectors to float32.

At export the writer records what it actually stored in `simulation/manifest.json`. Opening a take with `LeRobotEpisode` validates the native metadata, Parquet layouts, row counts and clocks without reading the simulation payload columns. `episode.inventory` exposes the finalized layout:

| Inventory key | Contents |
| --- | --- |
| `version` | Storage inventory version (`1`), separate from the recording header version. |
| `native` | `file`, `rows`, `features`, including the ordered `action` and `observation.state` labels. |
| `clocks` | `control`: `fps`, `stride`, `frame`, `seconds`; `simulation`: `period_s`, `step`, `nanoseconds`. |
| `fields[logical_name]` | `file`, `column`, `clock`, `rows`, `shape`, `dtype`. Native controls also have `names`; simulation fields have `track`. An alias copies the source entry and adds `alias_of`, rather than storing another column. |

`episode.step_indices(name)` returns a read-only NumPy `int64` array in row order. Simulation fields use stored `step` values; controls use validated frame indices times the control stride. Aliases resolve to the source steps. A sparse track with steps `[0, 2, 4]` is valid storage. Newton's `PhysicsTimeline.load_take()` additionally checks the checkpoint declaration against the live backend and inventory and requires every checkpoint field to cover the same consecutive ticks from zero. Neither a valid inventory nor matching application metadata makes a sparse checkpoint resumable.

Run the standalone compatibility test from the checkout with `python -m pytest --confcutdir=tools/episode_io tools/episode_io/tests/test_lerobot.py`.

## Lifecycle and timing

HDF5 motion output also uses exclusive creation. Streaming close preserves unpublished `_pending` data, and its `_pending_timeline` index, after a failure; explicit discard removes it. Once the recording process has closed the file, `StreamingHDF5DatasetFileHandler.recover(path)` (or `MotionStream.recover(path)` for a motion recording) publishes that episode as the next demo. HDF5 is not a journaled database: an interrupted low-level write may leave a partial block, which must not be treated as a validated continuation. Normal exports drain the worker before publishing. The transport reuses two host buffer slots and applies backpressure; a block has 100 physics ticks by default. Checkpoint capture at every tick is opt-in and can dominate storage. For raw-array throughput, sum each selected field's bytes per sample multiplied by its sample rate; compressed on-disk sizes are available in the episode TOC. Measure storage throughput for the actual robot before long collection runs.

`RigidMotionPlayback` consumes the reset-inclusive, regular physics timeline produced by this recorder. The generic timed-array SDK also supports independently timed and sparse streams; those do not by themselves define a resumable physics timeline. `PlaybackCamera` accepts `resolution` and `focal_length`; authored views honor the USD stage's up axis. `RigidMotionPlayback(render_device=...)` selects the rendering device without changing physics defaults.

## Application-owned settings metadata

The recording application owns the collection and meaning of settings metadata. The IsaacLab integration accepts a JSON-compatible `application_metadata` dictionary and preserves it in the recording header. In the LeRobot simulation manifest it appears under `recording.application`. The storage layer does not discover these settings, require a complete inventory, change backend defaults, or decide whether two machines are compatible for physics continuation.

Applications can organize relevant settings into three optional groups:

| Group | Common information to consider |
| --- | --- |
| `machine` | CPU/GPU model and architecture, selected execution devices, OS, driver versions, and relevant hardware capabilities. |
| `application` | Application version/source revision, task configuration, model/asset hashes, action ordering and dtype, controller settings and update cadence, seeds and randomization configuration. |
| `sdk_tools` | Namespaced SDK/library/compiler versions and build identities; effective backend settings such as precision, FMA/fast math, deterministic reduction modes, launch configuration, integrator, solver tolerances/iterations, collision options, and thread/math-library settings where applicable. |

For example, an application can add this structure alongside its existing metadata:

```python
application_metadata = {
    "settings": {
        "schema_version": 1,
        "machine": {},
        "application": {},
        "sdk_tools": {},
    },
}
```

This is an organizational convention, not a required SDK schema. The application may version its own structure, omit irrelevant groups, and use SDK/tool names such as `warp`, `newton`, or `cuda` within `sdk_tools`. Keep existing required adapter metadata, such as the `lerobot` block in the example above. Reuse authoritative timing, model, and checkpoint metadata already present instead of creating conflicting copies.

Record effective values when available, including backend and per-kernel overrides. An omitted value means it was not recorded; it does not establish that a default was used. Applications may distinguish unknown or unavailable values explicitly. Configuration that changes during a recording needs an appropriate per-episode or time-indexed representation rather than an inaccurate file-wide snapshot.

The recording/resume application decides which differences are informational, which merit a warning, and which prevent continuation. A machine difference alone is not a universal rejection rule, and matching settings alone is not a guarantee of cross-machine determinism. Strict continuation checks, such as the GR1T2 example's, are one application-specific policy, not requirements of the generic recorder.

Evolving state belongs in checkpoint streams: solver warm starts, actuator/controller/filter history, simulation time, and RNG state when used. A seed in settings metadata is not sufficient to restore a mid-episode random sequence.
