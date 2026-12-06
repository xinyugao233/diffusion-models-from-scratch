# Experiment records

These reports describe completed runs, including unsuccessful attempts. Results,
configs, logs, figures, and hashes remain at their original paths.

| Experiment | What was measured | Report |
|---|---|---|
| Epsilon prediction | Optimization on synthetic data and a fixed 16-image CIFAR-10 subset | [EXP001/try01](../Experiments/exp001-epsilon-prediction-learnability/try01/report.md) |
| CPU checkpoint resume | Exact equality of 100 uninterrupted updates and 50 + restore + 50 | [EXP002/try02](../Experiments/exp002-deterministic-checkpoint-resume/try02/report.md); [failed comparator in try01](../Experiments/exp002-deterministic-checkpoint-resume/try01/report.md) |
| DDPM sampling | Posterior arithmetic and a finite 1,000-call chain using an untrained model | [EXP003/try01](../Experiments/exp003-ddpm-reverse-sampling/try01/report.md) |
| CIFAR-10 training | 50,000 updates; fixed-seed EMA samples; separate GPU continuation from step 250 to 500 | [EXP004/try01](../Experiments/exp004-full-cifar-10-ddpm-training/try01/report.md) |
| DDPM/DDIM comparison | H100 NVL batch-16 runtime and qualitative images using the same EMA checkpoint | [EXP005/try01](../Experiments/exp005-ddim-sampling-speed-quality-comparison/try01/report.md) |

The [training summary](../Experiments/exp004-full-cifar-10-ddpm-training/try01/results/full/metrics_summary.json)
records 50,000 contiguous updates. The
[sampling results](../Experiments/exp005-ddim-sampling-speed-quality-comparison/try01/results/comparison.json)
record medians of 4.611 / 0.450 / 0.225 / 0.112 seconds for DDPM-1000 and
DDIM-100/50/25. Those are batch runtimes, not individual forward-pass timings.
See the [manifest](../Experiments/exp005-ddim-sampling-speed-quality-comparison/try01/results/manifest.json)
for source and checkpoint identities, and the [artifact inventory](maintenance/artifacts.md)
for files stored outside the repository. No FID/KID comparison was recorded.

[Historical reports](../Reports/) · [Plans referenced by the reports](plans/) · [Development history](archive/timeline.md)
