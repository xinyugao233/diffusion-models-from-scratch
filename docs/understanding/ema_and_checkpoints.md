# EMA and training checkpoints

## EMA update

After optimizer update `s`, the exponential moving average is

```math
\theta_{ema,s}=\gamma\theta_{ema,s-1}+(1-\gamma)\theta_s.
```

EMA starts as a detached copy of the model. A decay near one changes slowly;
a smaller decay follows recent parameters more closely. EMA can smooth noisy
updates for evaluation, but does not guarantee better images.

Only the raw model receives gradients and AdamW updates. EMA has no optimizer
or gradients and updates after `optimizer.step()`. This ordering includes the
new parameters in the average. Buffers are copied exactly after each update,
including integer counters; they are not averaged. Names, shapes, dtypes, and
devices must agree when EMA is updated or restored.

## What a training checkpoint stores

| State | Why it matters |
|---|---|
| Model parameters and buffers | Define the current denoiser |
| AdamW state | First/second moments, step counters, and parameter-group settings determine the next update |
| EMA parameters, buffers, decay, update count | Preserve the model used for evaluation |
| Global step and configuration | Restore data ordering, logging, and checkpoint cadence |
| Random state | Restore future timesteps, noise, and other random draws |
| Metadata | Identify the source and configuration used by the run |

A PyTorch `state_dict` holds named tensors and simple metadata. The code rebuilds
the expected objects and loads their state dictionaries rather than unpickling
whole model objects. Model weights alone cannot restore an optimization trajectory.

The checkpoint always records Python and torch CPU RNG state, with optional
named `torch.Generator` streams, explicitly used CUDA devices, and NumPy RNG.
The CPU resume experiment used Python and torch randomness, without CUDA or
NumPy randomness.

## Save and restore ordering

Save after a completed update:

```text
loss.backward()
optimizer.step()
ema.update(model)
increment global step
capture RNG and save state dictionaries
```

On resume, reconstruct the model, optimizer, and EMA, then load their state,
step, and configuration. Restore RNG last: constructing a model consumes random
numbers and would otherwise displace the restored stream.

The writer refuses existing paths and publishes through a temporary file.
Loaders check schema and configuration compatibility; checks differ between
training and offline recovery. Optimizer tensor validation is incomplete, so
successful loading is not proof that every stored value is valid. See
[recovery and persistence limits](../maintenance/recovery.md).

## What was demonstrated

[EXP002/try02](../../Experiments/exp002-deterministic-checkpoint-resume/try02/results/resume_summary.json)
compared a 100-update CPU run with 50 updates, checkpoint restoration in rebuilt
objects, and 50 further updates. Model, EMA, AdamW, all losses, global step, and
the next noise/timestep/Python draw and loss matched exactly. The control without
RNG restoration produced a different next draw. The
[first attempt](../../Experiments/exp002-deterministic-checkpoint-resume/try01/report.md)
failed because its comparator rejected equivalent mapping container types;
that record remains available.

[GPU continuation](../../Experiments/exp004-full-cifar-10-ddpm-training/try01/results/gate_b/segment_summary_000250_000500.json)
restored step 250 and reached step 500 in a new process. Its repeated-sample
check concerns inference from a fixed checkpoint. It does not establish equality
with uninterrupted GPU training, which was not compared.

These results support exact CPU resume under the recorded conditions and
successful GPU continuation. They do not establish cross-platform determinism.

## Training versus inference

Repeated sampling needs fixed weights, initial noise, and, for DDPM, reverse
noise. Exact training continuation additionally needs optimizer, data order,
step, and RNG state. The [inference bundle](../maintenance/inference.md) contains
EMA weights and model/schedule metadata; it cannot resume training.

For implementation details, read [EMA](../../src/diffusion_models/ema.py),
[checkpointing](../../src/diffusion_models/checkpointing.py), and the
[resume validation script](../../scripts/run_resume_validation.py).
