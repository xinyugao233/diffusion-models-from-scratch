# Documentation and history

Start with the [README](../../README.md) for the project and
[experiment index](../experiments.md) for recorded runs.

| Material | Role and location |
|---|---|
| Active implementation | Source, scripts, configs, tests, packaging, and CI remain in place |
| Technical explanations | Derivations in `docs/`; architecture, training, and sampling notes in `docs/understanding/` |
| Checkpoints and inference | [Recovery](recovery.md) and [inference](inference.md) describe the current interfaces and limits |
| Experimental records | `Experiments/` and `Reports/` retain results, failures, figures, logs, and provenance at their original paths |
| Historical protocols | `docs/plans/` stays in place because experiment metadata and reports refer to those paths |
| Historical development notes | `docs/archive/` contains the original specification, timeline, context, state, and thinking notes |
| Maintenance records | Logs, hashes, inventories, and dated reviews remain in `docs/maintenance/`; they describe the review at that time |

The original [specification](../archive/PROJECT_SPEC.md) and
[timeline](../archive/timeline.md) were archived byte-for-byte. The root
[PROJECT_SPEC.md](../../PROJECT_SPEC.md) retains active conventions used by
[AGENTS.md](../../AGENTS.md). The experiment index moved into `docs/` and now uses
clickable report links. Unused `Literature/`, `Meetings/`, and `Paper/` placeholders
were removed; they held no content beyond `.gitkeep` files.

Historical notes retain their time-relative statements. No completed experiment,
configuration, original result image, raw log, or artifact inventory was moved or
rewritten during the presentation cleanup. The inaccurate standalone-installation
description was corrected in the review prose; its original log is unchanged.
