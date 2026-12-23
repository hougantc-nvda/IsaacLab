* Added ``NewtonRewindBackend.from_manager`` to bind the live solver, state and control of Isaac Lab's Newton physics,
  and ``NewtonRewindBackend.from_rows`` to copy one recorded row of a take into device checkpoint storage.
* Added :meth:`~isaaclab_newton.physics.NewtonManager.notify_state_restored` to publish state that a checkpoint
  restore wrote in place to asset data and renderers, without resetting the solver.
