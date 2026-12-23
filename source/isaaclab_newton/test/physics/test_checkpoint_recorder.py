# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Round-trip a Newton checkpoint through the real recorder and HDF5 file."""

from types import SimpleNamespace

import h5py
import newton
import pytest
import warp as wp
from isaaclab_newton.checkpoints import MuJoCoWarpCheckpoint
from isaaclab_newton.recorders import NewtonCheckpointRecorder
from newton.solvers import SolverMuJoCo

from isaaclab.managers import RecorderManager, RecorderManagerBaseCfg, RecorderTermCfg
from isaaclab.utils import configclass


@configclass
class CheckpointCfg(RecorderManagerBaseCfg):
    newton = RecorderTermCfg(class_type=NewtonCheckpointRecorder)


def test_unsupported_solver_rejected():
    """Reject unsupported backends before recording starts."""
    env = SimpleNamespace(
        num_envs=1,
        sim=SimpleNamespace(backend_manager=SimpleNamespace(backend=SimpleNamespace(solver=object(), actuators=None))),
    )
    with pytest.raises(NotImplementedError, match="does not support MuJoCo Warp checkpoints"):
        NewtonCheckpointRecorder(CheckpointCfg().newton, env)
    env.num_envs = 2
    with pytest.raises(ValueError, match="single environment"):
        NewtonCheckpointRecorder(CheckpointCfg().newton, env)


def test_checkpoint_file_round_trip(tmp_path):
    """Row zero is reset. Restoring a contact-rich row reproduces the following 2 ms steps."""
    builder = newton.ModelBuilder()
    body = builder.add_body(xform=wp.transform((0.0, 0.0, 0.11), wp.quat_identity()))
    builder.add_shape_box(body=body, hx=0.1, hy=0.1, hz=0.1)
    builder.add_ground_plane()
    model = builder.finalize()
    state, dst, control = model.state(), model.state(), model.control()
    newton.eval_fk(model, state.joint_q, state.joint_qd, state)
    solver = SolverMuJoCo(model, use_mujoco_contacts=True, deterministic=wp.DeterministicMode.RUN_TO_RUN)
    backend = SimpleNamespace(solver=solver, state_0=state, control=control, actuators=None)
    env = SimpleNamespace(
        num_envs=1,
        device=str(model.device),
        sim=SimpleNamespace(
            is_playing=lambda: True,
            backend_manager=SimpleNamespace(backend=backend, notify_state_restored=lambda: None),
        ),
        cfg=SimpleNamespace(
            decimation=2, sim=SimpleNamespace(dt=0.002, render_interval=1), scene=SimpleNamespace(num_envs=1)
        ),
    )

    def advance():
        solver.step(state, dst, control, None, 0.002)
        state.assign(dst)

    manager = RecorderManager(CheckpointCfg(dataset_export_dir_path=str(tmp_path)), env)
    term = manager.get_term("newton")
    try:
        manager.record_post_reset([0])
        for _ in range(60):
            advance()
            manager.record_post_physics_decimation_step()
        manager.export_episodes([0])
    finally:
        manager.close()
    with h5py.File(tmp_path / "dataset.hdf5") as dataset:
        episode = dataset["data/demo_0"]
        positions = episode["newton/joint_q"][:]
        assert len(positions) == 61 and positions[0, 2] > positions[20, 2]
        assert solver.mjw_data.nacon.numpy().sum() > 0
        with pytest.raises(ValueError, match="Missing Newton checkpoint row"):
            term.restore(episode, 61)
        term.restore(episode, 40)
        assert state.joint_q.numpy().tobytes() == positions[40].tobytes()
        adapter = MuJoCoWarpCheckpoint(solver)
        pointers = state.joint_q.ptr, control.joint_f.ptr
        for tick in range(41, 61):
            advance()
            snapshot = adapter.capture(state, control)
            for key, array in snapshot.items():
                assert array.numpy().tobytes() == episode["newton"][key][tick].tobytes(), (tick, key)
        assert pointers == (state.joint_q.ptr, control.joint_f.ptr)

        # Rejected snapshots must leave every live integration field untouched.
        before = adapter.capture(state, control)
        bad = dict(before)
        del bad["integration_v1"]
        with pytest.raises(ValueError, match="fields"):
            adapter.restore(state, control, bad)
        with pytest.raises(ValueError, match="model or runtime"):
            adapter.restore(state, control, dict(before, model_sha256=wp.zeros_like(before["model_sha256"])))
        with pytest.raises(ValueError, match="overflow"):
            adapter.restore(state, control, dict(before, overflow=wp.ones_like(before["overflow"])))
        invalid = wp.empty_like(before["joint_q"])
        invalid.fill_(float("nan"))
        with pytest.raises(ValueError, match="Non-finite"):
            adapter.restore(state, control, dict(before, joint_q=invalid))
        signature = before["model_sha256"]
        short = wp.array(
            ptr=signature.ptr, shape=signature.shape, dtype=signature.dtype, device=signature.device, capacity=1
        )
        insufficient = dict(before, model_sha256=short)
        with pytest.raises(ValueError, match="Insufficient checkpoint storage"):
            adapter.restore(state, control, insufficient)
        with pytest.raises(ValueError, match="Insufficient checkpoint storage"):
            adapter.capture(state, control, out=insufficient)
        after = adapter.capture(state, control)
        for key in before:
            assert before[key].numpy().tobytes() == after[key].numpy().tobytes(), key

        # The backend builds a new solver when it restarts. The term must follow the live one.
        first_binding = term._bind()
        backend.solver = SolverMuJoCo(model, use_mujoco_contacts=True, deterministic=wp.DeterministicMode.RUN_TO_RUN)
        _, rows = term.record_post_physics_decimation_step()
        assert term._bind() is not first_binding and term._bind().solver is backend.solver
        assert rows["joint_q"].shape == (1, *state.joint_q.shape)

        # Newton actuators keep state outside the solver, so the term must refuse to sample or restore.
        backend.actuators = object()
        with pytest.raises(NotImplementedError, match="Newton actuators"):
            term.record_post_physics_decimation_step()
        with pytest.raises(NotImplementedError, match="Newton actuators"):
            term.restore(episode, 40)
