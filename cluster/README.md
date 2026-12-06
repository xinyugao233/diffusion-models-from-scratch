# Slurm training and sampling

These scripts describe the recorded Hellbender setup. They contain account-specific
source, environment, and dataset paths; review those paths before adapting them to
another account. Training uses the full CIFAR-10 configuration in
[`configs/full_cifar10_training.json`](../configs/full_cifar10_training.json).
The existing training wrapper requests one H100 GPU and up to 48 hours per job.

Run compute only through Slurm. A new submission requires approval for its source
commit, conditions, resources, and output paths. The examples below document the
stages; submit each stage separately after checking the preceding result.

## Training examples

`sbatch_train.sh` requires **`PERSISTENT_ROOT`**. Replace the placeholders with
writable persistent locations. Use a new run directory; to continue an interrupted
run, use its existing root or the parent of a
[recovered stage directory](../docs/maintenance/recovery.md).

```bash
run_commit=$(git rev-parse HEAD)
export PERSISTENT_ROOT=/path/to/persistent/results/new-run
log_root=/path/to/persistent/slurm-logs
mkdir -p "$log_root"

sbatch --output="$log_root/setup-%j.out" cluster/sbatch_setup_env.sh
sbatch --export=ALL,RUN_COMMIT="$run_commit" \
  --output="$log_root/checks-%j.out" cluster/sbatch_checks.sh

sbatch --export=ALL,RUN_COMMIT="$run_commit",PERSISTENT_ROOT="$PERSISTENT_ROOT" \
  --output="$log_root/gate-a-%j.out" cluster/sbatch_train.sh gate_a 20

sbatch --export=ALL,RUN_COMMIT="$run_commit",PERSISTENT_ROOT="$PERSISTENT_ROOT" \
  --output="$log_root/gate-b-250-%j.out" cluster/sbatch_train.sh gate_b 250

sbatch --export=ALL,RUN_COMMIT="$run_commit",PERSISTENT_ROOT="$PERSISTENT_ROOT" \
  --output="$log_root/gate-b-500-%j.out" \
  cluster/sbatch_train.sh gate_b 500 checkpoint_step_000250.pt

sbatch --export=ALL,RUN_COMMIT="$run_commit",PERSISTENT_ROOT="$PERSISTENT_ROOT" \
  --output="$log_root/full-50000-%j.out" cluster/sbatch_train.sh full 50000
```

The wrappers require a clean checkout matching `RUN_COMMIT`. The 20-update stage
checks basic training; the 250-to-500 continuation checks resume wiring and
repeated sampling, not equality with uninterrupted GPU training.

Training writes under `$PERSISTENT_ROOT/<stage>`. At scheduled checkpoint
boundaries it also stages a checkpoint and log prefix to
`${DURABLE_ROOT:-$PERSISTENT_ROOT/<stage>/durable}`. Job-local caches and active
work use `$SLURM_TMPDIR`, or a job-specific `/tmp` fallback; the EXIT trap copies
remaining outputs. This has not been tested for node-loss durability.

Use the documented checkpoint boundaries. Other allowed segment endpoints can
finish without saving a checkpoint at the final step. A completion marker also
does not certify the configured loss-ratio criterion; inspect the metrics and
samples. The historical [training report](../Reports/milestone_06.md) records
those checks separately.

## Recorded DDIM comparison

The comparison uses the trained EMA checkpoint without training or downloading
data. With `run_commit` and `log_root` set as above, its original command was:

```bash
sbatch --export=ALL,RUN_COMMIT="$run_commit" \
  --output="$log_root/ddim-comparison-%j.out" \
  cluster/sbatch_ddim_comparison.sh
```

This wrapper has a fixed historical `EXP005/try01` destination and refuses it
if it already exists. `PERSISTENT_ROOT` does not override that destination.
A new comparison would need separately approved paths and execution. See the
[original protocol and results](../Experiments/exp005-ddim-sampling-speed-quality-comparison/try01/report.md).
