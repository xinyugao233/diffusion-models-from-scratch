# Diffusion Models from Scratch

[![CPU checks](https://github.com/xinyugao233/diffusion-models-from-scratch/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/xinyugao233/diffusion-models-from-scratch/actions/workflows/ci.yml)

A PyTorch implementation of unconditional DDPM and DDIM on CIFAR-10, with a
custom time-conditioned U-Net, epsilon-prediction training, EMA, and checkpointing.
The diffusion algorithms and U-Net use PyTorch primitives rather than a prebuilt
diffusion framework.

[Run the CPU demo](#quickstart) · [Read the code](#code-navigation) · [Experiment records](docs/experiments.md)

## Results

On an NVIDIA H100 NVL, DDIM-50 reduced median sampling time for a **batch of 16
images from 4.611 s to 0.225 s (20.52×)** compared with DDPM-1000, using the same
trained EMA denoiser. The model completed 50,000 updates on the full CIFAR-10
training split; its DDPM samples are shown below.

<img src="Experiments/exp004-full-cifar-10-ddpm-training/try01/figures/full/ema_samples_step_050000.png" width="320" alt="DDPM samples from the 50,000-update EMA checkpoint">

| Sampler | Network evaluations | Median runtime | Speedup |
|---|---:|---:|---:|
| DDPM | 1000 | 4.611 s | 1.00× |
| DDIM | 100 | 0.450 s | 10.24× |
| DDIM | 50 | 0.225 s | 20.52× |
| DDIM | 25 | 0.112 s | 41.03× |

All conditions used the same initial-noise batch and trained EMA weights.
Timings are medians of three CUDA-synchronized repeats; DDIM uses `eta=0`.
Image quality was assessed qualitatively. This comparison measures sampling
runtime and provides a qualitative image comparison; it does not establish
equivalent FID or KID.

![Paired DDPM-1000 and DDIM-100, DDIM-50, and DDIM-25 samples](figures/presentation_v2/sampling_comparison.png)

[Timing records](Experiments/exp005-ddim-sampling-speed-quality-comparison/try01/results/comparison.json) · [Benchmark report](Reports/milestone_07.md) · [Training report and progression](Reports/milestone_06.md)

## Implementation

- Linear DDPM noise schedule and closed-form forward diffusion.
- Custom **12.85M-parameter U-Net** with residual blocks, timestep embeddings,
  skip connections, and attention at 16×16 resolution.
- Epsilon-prediction MSE training with AdamW and EMA after each optimizer update.
- Checkpoints preserve model, optimizer, EMA, training step, configuration, and
  random state; [recovery details](docs/maintenance/recovery.md).
- Ancestral DDPM and deterministic DDIM sampling reuse the same denoiser.

For `alpha_t = 1 - beta_t` and `bar_alpha_t = product(alpha_1, ..., alpha_t)`:

```text
x_t = sqrt(bar_alpha_t) x_0 + sqrt(1 - bar_alpha_t) epsilon,  epsilon ~ N(0, I)
L = E[ ||epsilon - epsilon_theta(x_t, t)||^2 ]
```

See the [forward derivation](docs/ddpm_forward_process.md),
[DDPM reverse process](docs/ddpm_reverse_process.md), and
[DDIM update](docs/ddim_sampling.md). The
[U-Net notes](docs/understanding/unet.md) explain the architecture.

## Quickstart

Use Python 3.13 and the pinned review dependencies. Installation needs network
access; the synthetic CPU demo needs no GPU, CIFAR-10 download, or weights.
Run from the repository root:

```bash
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -c constraints-review.txt -e '.[dev]'
python scripts/run_synthetic_optimization.py --config configs/public_cpu_demo.json --output-dir "${DEMO_OUTPUT:-outputs/cpu-demo}"
```

Expected: `passed: true`, 39 epsilon-prediction updates plus one attention
fixture update, and `metrics.jsonl` / `summary.json` in the output directory.
This validates optimization on a fixed synthetic batch with a small U-Net;
it does not reproduce the trained CIFAR-10 model. For another run, set
`DEMO_OUTPUT=outputs/cpu-demo-2`; existing output directories are refused.

### Trained inference

**Trained weights are not publicly distributed.** The displayed images cannot
be reproduced from a checkout alone. With a local EMA inference bundle:

```bash
python scripts/sample.py --checkpoint /path/to/ema-50000-v1.pt \
  --output-dir outputs/samples-01 --device cpu --sampler ddim \
  --inference-steps 50 --sample-count 16 --seed 0
```

[Bundle format and export](docs/maintenance/inference.md) · [Slurm training instructions](cluster/README.md)

## Code navigation

| Component | File |
|---|---|
| Forward diffusion | [ddpm.py](src/diffusion_models/diffusion/ddpm.py) |
| Noise schedule | [schedules.py](src/diffusion_models/diffusion/schedules.py) |
| U-Net | [unet.py](src/diffusion_models/models/unet.py) |
| Training | [training.py](src/diffusion_models/training.py) |
| DDPM sampling | [sampling.py](src/diffusion_models/diffusion/sampling.py) |
| DDIM sampling | [ddim.py](src/diffusion_models/diffusion/ddim.py) |

## Testing

In the activated environment:

```bash
python -m pytest -q
python -m ruff check .
python -m ruff format --check .
python scripts/check_document_links.py
```

The 83 CPU tests cover data transforms, diffusion equations, U-Net behavior, optimization,
EMA and checkpoint restoration, interrupted-log recovery, both samplers, inference
bundles, and figure regression. CI also installs the package and runs the public
demo without downloading CIFAR-10. [Installation record](docs/maintenance/verification.md).

## Limitations

- No quantitative FID/KID comparison; timings apply to the recorded benchmark.
- Trained weights are unavailable publicly, limiting independent reproduction.
- Exact resume equality was demonstrated on CPU: 100 updates versus 50 + restore
  + 50. GPU training continued from step 250 to 500 without an uninterrupted
  GPU baseline; bitwise equality across devices or environments is not established.

## References

- Ho et al., [Denoising Diffusion Probabilistic Models](https://arxiv.org/abs/2006.11239), 2020.
- Song et al., [Denoising Diffusion Implicit Models](https://arxiv.org/abs/2010.02502), 2020.
