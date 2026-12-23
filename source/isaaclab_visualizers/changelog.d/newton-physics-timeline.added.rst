* Added **Record Physics** and a **Frame** slider to the Newton visualizer's Simulation section. Recording keeps
  Newton physics checkpoints in device memory; the slider restores an earlier frame while the simulation is held,
  and **Resume Simulation** continues from it. ``NewtonGLVisualizer.timeline`` exposes the same frames to scripts.
* Added **Load Take** to the Newton visualizer, which opens the Newton checkpoints of a recorded HDF5 or LeRobot
  take for scrubbing and resuming. For LeRobot it checks the solver, complete checkpoint layout and consecutive
  physics ticks starting at reset before replacing the timeline or restoring the first row. It restores physics only.
