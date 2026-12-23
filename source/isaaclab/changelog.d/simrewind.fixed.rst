* Fixed recorder terms that sample every physics step silently recording once per environment step when the
  physics backend runs the decimation loop, for example with Newton actuators. The environment now raises an
  error on its first step instead.
