# reproduce_core simplifications

This document lists differences between `reproduce_core.py` and the full
SWE-smith pipeline.

1) Repo profiles are not inlined.
- `reproduce_core.py` uses `swesmith.profiles.registry` to access per-repo
  configuration (dockerfiles, test commands, timeouts). Those profile classes
  are defined in `swesmith/profiles/*` and are not copied into the single file.

2) PR mirror generation is omitted.
- The script does not include the PR mirror collection/generation utilities
  from `swesmith/bug_gen/mirror/*`. The pipeline focuses on bug injection,
  issue generation, and dataset synthesis.

3) Harness evaluation and repair are not included.
- `swesmith/harness/eval.py` and `swesmith/harness/repair.py` are not copied.
  The script only includes validation (`valid.py`) and dataset assembly
  (`gather.py`), which are the core synthesis steps requested.

4) CLI orchestration is new.
- The top-level `run_pipeline` function combines multiple stages into a single
  command, which is not present as a unified entrypoint in the original repo.
  The underlying stage logic is copied from source modules without simplification.
