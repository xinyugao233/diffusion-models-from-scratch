# Checkpoints and interrupted-run recovery

Checkpoints save model parameters, AdamW state, EMA, training step,
configuration, and random state. Restoring this state lets training continue;
exact equality with an uninterrupted run is a separate property to test.

[EXP002/try02](../../Experiments/exp002-deterministic-checkpoint-resume/try02/results/resume_summary.json)
compared 100 uninterrupted CPU updates against 50 updates, reconstruction from a
checkpoint, and 50 more updates. Model, optimizer, EMA, losses, step, and the
next random draws matched exactly. The
[GPU record](../../Experiments/exp004-full-cifar-10-ddpm-training/try01/results/gate_b/segment_summary_000250_000500.json)
shows continuation from step 250 to 500, without an uninterrupted GPU baseline.

## Recover an interrupted log

For a trusted checkpoint at step `k`, the CPU utility checks configuration and
metadata, model/EMA tensors, and state restoration. It copies contiguous,
finite-loss records `1..k` into a new directory. Later or malformed trailing
bytes are retained as `interrupted_tail.bin`; the original files are unchanged.
The recovery manifest records source, checkpoint, prefix, and tail hashes.

```bash
python scripts/recover_training_run.py --checkpoint /path/to/checkpoint_step_005000.pt --log /path/to/metrics.jsonl --config configs/full_cifar10_training.json --stage full --output-dir /path/to/new-continuation/full
```

The destination must be new or empty. The checkpoint is copied to `checkpoints/`.
For step zero, no empty metrics file is created. Set `PERSISTENT_ROOT` to the
parent of the recovered stage directory when using the
[Slurm launcher](../../cluster/README.md).

## Persistence and limits

Each scheduled checkpoint boundary stages a checkpoint and matching log prefix.
Writes use a sibling temporary file, flush/fsync, and an exclusive hard link;
existing destinations are refused. If log staging fails after checkpoint staging,
recovery still needs the matching original log. Unsupported filesystems fail.

The checks detect schema, configuration, and model/EMA tensor problems, but do
not comprehensively validate optimizer tensor shapes or finite values. They do
not guarantee detection of every corrupted checkpoint. The direct training
loader also has different checks from the offline recovery utility.

[CPU tests](../../tests/test_recovery_inference.py) cover interrupted writes,
log recovery, and exact toy continuations. Node loss, SIGKILL, and network
filesystem durability have not been tested. See the
[EMA and checkpoint explanation](../understanding/ema_and_checkpoints.md) for
state ordering and the differences between training and inference checkpoints.
