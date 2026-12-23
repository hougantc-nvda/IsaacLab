* Added file-wide application metadata that recorders can persist before collecting their first sample.
* Added ``RecorderTerm.recording_descriptor()`` so a term can describe the data it records. The default returns ``None``.
* Added an optional single-environment HDF5 writer that compresses bounded blocks in the background, publishes completed episodes on export and can recover an unpublished episode after an interrupted run.
* Added an opt-in per-episode table of contents (``write_toc``) with actual dataset layouts and storage sizes.
* Added an application-supplied timed recorder factory for streaming recordings. It preserves each field's physics-step and nanosecond indices, and core Isaac Lab imports no optional encoder package.
* Added a streaming writer base that lets ``RecorderManager`` share the background queue and sample indexing across storage formats.
