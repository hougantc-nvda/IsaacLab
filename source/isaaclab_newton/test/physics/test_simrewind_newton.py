# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Real Newton GPU checks using only procedurally generated boxes and forces."""

import newton
import numpy as np
import pytest
import warp as wp
from isaaclab_newton.checkpoints import MuJoCoWarpCheckpoint
from isaaclab_newton.simrewind import NewtonRewindBackend
from newton.solvers import SolverMuJoCo

from isaaclab.simrewind import SimRewind
from isaaclab.test.utils import DeviceScope, test_devices

WORLDS = 4
pytestmark = [pytest.mark.integration, pytest.mark.parametrize("device", test_devices(DeviceScope.CUDA))]


def _scene(device, mode=wp.DeterministicMode.RUN_TO_RUN, *, visual_shape=False, half_height=0.1):
    base = newton.ModelBuilder()
    box = base.add_body(xform=wp.transform((0.0, 0.0, 0.11), wp.quat_identity()))
    if visual_shape:
        # Massless and non-colliding, added first so that it shifts the index of every later shape.
        visual = newton.ModelBuilder.ShapeConfig(density=0.0, has_shape_collision=False, has_particle_collision=False)
        base.add_shape_box(body=box, hx=0.1, hy=0.1, hz=0.1, cfg=visual)
    base.add_shape_box(body=box, hx=0.1, hy=0.1, hz=half_height)
    base.add_ground_plane()
    builder = newton.ModelBuilder()
    builder.replicate(base, copy_count=WORLDS, spacing=(0.0, 0.0, 0.0), separate_worlds=True)
    model = builder.finalize(device=device)
    state, dst, control = model.state(), model.state(), model.control()
    newton.eval_fk(model, state.joint_q, state.joint_qd, state)
    solver = SolverMuJoCo(model, use_mujoco_contacts=True, enable_sleeping=False, deterministic=mode)
    return solver, state, dst, control


def _read(adapter, state, control):
    with wp.ScopedDevice(adapter.device):
        return {k: v.numpy().copy() for k, v in adapter.capture(state, control).items()}


def _compare(actual, expected, step):
    assert actual.keys() == expected.keys()
    for name, value in actual.items():
        assert value.tobytes() == expected[name].tobytes(), (step, name)


def test_contact_continuation_mixed_parents_and_new_commands(device):
    """Compare every resumed step with a complete run initialized in the requested world order."""
    solver, state, dst, control = _scene(device)
    adapter = MuJoCoWarpCheckpoint(solver)
    obs = solver.observables({solver.ObservableKind.OVERFLOW})
    rewind = SimRewind(NewtonRewindBackend(adapter, state, control, replicated_worlds=True), require_repeatable=True)
    initial = rewind.capture(0)
    pointers = state.joint_q.ptr, control.joint_f.ptr

    def step(forces):
        values = np.zeros((WORLDS, 6), dtype=np.float32)
        values[:, 0] = forces
        state.body_f.assign(values)
        solver.step(state, dst, control, None, 0.002, observables=obs)
        state.assign(dst)
        assert not obs.overflow.numpy().any()

    def prefix(xs):
        rewind.restore(initial)
        control.joint_f.zero_()
        q = state.joint_q.numpy().copy().reshape(WORLDS, -1)
        q[:, 0] = xs
        state.joint_q.assign(q.ravel())
        newton.eval_fk(solver.model, state.joint_q, state.joint_qd, state)
        for _ in range(40):
            step(0.0)
        assert solver.mjw_data.nacon.numpy().sum() > 0
        # Distinguish pending forces and control rows even if the next input overwrites them.
        forces = np.zeros((WORLDS, 6), dtype=np.float32)
        forces[:, 1] = xs
        state.body_f.assign(forces)
        control.joint_f.assign(-forces.ravel())
        with wp.ScopedDevice("cpu"):
            return rewind.capture(40)

    def suffix():
        frames = []
        for i in range(20):
            step(np.array([-2.0, 0.0, 2.0, -1.0]) * (i + 1))
            frames.append(_read(adapter, state, control))
        return frames

    left = prefix([0.1, 0.2, 0.3, 0.4])
    reference = suffix()
    assert rewind.restore(left, expected_tick=40) == 40
    for tick, (got, expected) in enumerate(zip(suffix(), reference, strict=True), 41):
        _compare(got, expected, tick)

    right = prefix([-0.1, -0.2, -0.3, -0.4])
    rows = [(left, 2), (right, 0), (left, 2), (right, 1)]
    # Independent full prefix in the destination order, followed by distinct commands.
    prefix([0.3, -0.1, 0.3, -0.2])
    direct = _read(adapter, state, control)
    reference = suffix()
    assert not np.array_equal(
        reference[-1]["joint_q"].reshape(WORLDS, -1)[[0]], reference[-1]["joint_q"].reshape(WORLDS, -1)[[2]]
    )
    for _ in range(2):  # exercise scratch reuse without consuming either saved state
        with wp.ScopedDevice("cpu"):
            assert rewind.restore_worlds(rows, expected_tick=40) == 40
            assert wp.get_device().is_cpu
        _compare(_read(adapter, state, control), direct, 40)
        for tick, (got, expected) in enumerate(zip(suffix(), reference, strict=True), 41):
            _compare(got, expected, tick)
    assert pointers == (state.joint_q.ptr, control.joint_f.ptr)


def test_invalid_source_cannot_be_hidden_by_valid_parent_or_unselected_row(device):
    """Reject corrupt parents before any live buffer changes, even for discarded source rows."""
    solver, state, _, control = _scene(device)
    adapter = MuJoCoWarpCheckpoint(solver)
    backend = NewtonRewindBackend(adapter, state, control, replicated_worlds=True)
    saved = backend.capture()
    control.joint_f.fill_(0.25)
    before = _read(adapter, state, control)
    short_view = wp.array(
        ptr=adapter.signature.ptr, shape=adapter.signature.shape, dtype=wp.uint8, device=adapter.device, capacity=1
    )
    for key, bad, match in [
        ("model_sha256", wp.zeros_like(adapter.signature), "model"),
        ("model_sha256", short_view, "storage"),
        ("overflow", wp.array([0, 1, 0, 0], dtype=wp.int32, device=adapter.device), "overflow"),
        ("body_q", wp.zeros(1, dtype=wp.transform, device=adapter.device), "array"),
        ("joint_q", wp.clone(state.joint_q), "Non-finite"),
        ("integration_v1", None, "fields"),
    ]:
        if key == "joint_q":
            values = bad.numpy().copy()
            values[-1] = np.nan  # only row zero of this parent was requested
            bad.assign(values)
        payload = dict(saved)
        if bad is None:
            del payload[key]
        else:
            payload[key] = bad
        with pytest.raises(ValueError, match=match):
            backend.restore_worlds([(payload, 0)] + [(saved, 1)] * 3)
        _compare(_read(adapter, state, control), before, key)
    ordinary = SimRewind(NewtonRewindBackend(adapter, state, control))
    with pytest.raises(NotImplementedError, match="fan-out"):
        ordinary.restore_worlds([(ordinary.capture(0), 1)] * WORLDS)


def test_visual_only_shapes_do_not_change_checkpoint_compatibility(device):
    """A checkpoint restores into a scene that also loaded visual shapes, but not into different physics."""
    solver, state, _, control = _scene(device)
    names = solver.mj_model.names
    saved = MuJoCoWarpCheckpoint(solver).capture(state, control)
    expected = {name: value.numpy().tobytes() for name, value in saved.items()}

    solver, state, _, control = _scene(device, visual_shape=True)
    assert solver.mj_model.names != names  # the visual shape renamed the collision geoms
    state.joint_q.fill_(0.5)
    adapter = MuJoCoWarpCheckpoint(solver)
    adapter.restore(state, control, saved)
    assert {name: value.numpy().tobytes() for name, value in adapter.capture(state, control).items()} == expected

    solver, state, _, control = _scene(device, half_height=0.12)
    with pytest.raises(ValueError, match="model or runtime"):
        MuJoCoWarpCheckpoint(solver).restore(state, control, saved)


def test_fast_mode_is_explicit_and_graph_capture_is_rejected(device):
    """A fast solver cannot promise repeatability, and checkpoints cannot run inside graph capture."""
    solver, state, dst, control = _scene(device, wp.DeterministicMode.NOT_GUARANTEED)
    adapter = MuJoCoWarpCheckpoint(solver)
    backend = NewtonRewindBackend(adapter, state, control, replicated_worlds=True)
    with pytest.raises(ValueError, match="repeatable mode"):
        SimRewind(backend, require_repeatable=True)
    rewind = SimRewind(backend)
    saved = rewind.capture(0)
    rows = [(saved, 1)] * WORLDS
    with wp.ScopedCapture(device=adapter.device):
        wp.copy(dst.joint_q, state.joint_q)
        with pytest.raises(RuntimeError, match="graph capture"):
            rewind.capture(1)
        with pytest.raises(RuntimeError, match="graph capture"):
            rewind.restore(saved)
        with pytest.raises(RuntimeError, match="graph capture"):
            rewind.restore_worlds(rows)
    assert rewind.restore_worlds(rows) == 0
