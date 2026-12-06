# Project scope and conventions

Implement unconditional DDPM and deterministic DDIM on CIFAR-10 using PyTorch,
including a custom U-Net, epsilon-prediction training, EMA, and checkpointing.
The [README](README.md) describes the implementation and its measured results.

## Development conventions

- Follow the workspace research rules and [AGENTS.md](AGENTS.md).
- Derive mathematical changes before implementing them. Use explicit seeds.
- Images use `(N, C, H, W)` layout; CIFAR-10 images have shape `(N, 3, 32, 32)`.
- Model-space images lie in `[-1, 1]`. Invert normalization before visualization
  and clamp only at the final display boundary.
- Mathematical timesteps are `1..T`. Code index `0` applies the first beta,
  so it is close to, but not identical to, the clean image.
- The recorded baseline uses a linear schedule with 1,000 steps and betas
  from `1e-4` to `2e-2`. Preserve historical configurations and results.
- Raw datasets belong under ignored `data/`; do not commit downloaded data.
- New runs must use new output paths. Do not overwrite completed experiments.
- Training, expensive evaluation, and cluster jobs require explicit approval.

## Scope

The recorded work covers CIFAR-10 training and a DDPM/DDIM sampling comparison.
It does not establish quantitative image-quality parity, generalization,
cross-hardware performance, or universal exact resume. Class conditioning,
distributed training, additional datasets, deployment, EDM, and flow matching
are outside this project's current scope.

## Historical material

The [original specification](docs/archive/PROJECT_SPEC.md) and
[timeline](docs/archive/timeline.md) preserve the milestone history.
[Experiment records](docs/experiments.md) link to the original reports and data.
The plans in `docs/plans/` remain at their original paths because reports and
metadata refer to them; they describe historical protocols, not new work orders.
