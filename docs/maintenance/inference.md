# Trained inference

**Trained weights are not publicly distributed.** The original 50K checkpoint
was recovered and an EMA-only bundle exported during the 2026-11-02 maintenance
review. The [artifact inventory](artifacts.md) records local hashes; it is not a
download location. Publishing weights and choosing a license remain owner decisions.

## Model

- Data: full CIFAR-10 training split; 32×32 RGB, normalized to `[-1, 1]`.
- Architecture: custom U-Net with 12,852,547 parameters.
- Training: 50,000 updates; inference uses EMA weights.
- Schedule: linear DDPM, 1,000 steps, beta `1e-4..0.02`, float32.
- Source: `EXP004/try01/full/checkpoints/checkpoint_step_050000.pt`.
- Source SHA-256: `f6b64f7028432ac1690029564610918e68e0c45b5188a97961863eadd79b17b9`.

The model is intended for implementation study and educational inference.
The [historical benchmark](../../Experiments/exp005-ddim-sampling-speed-quality-comparison/try01/results/manifest.json)
does not establish FID/KID parity, privacy, deployment suitability, or performance
on other hardware.

## Export and sample

Use a trusted training checkpoint with an independently recorded checksum:

```bash
python scripts/export_inference.py --checkpoint /path/to/checkpoint_step_050000.pt --expected-sha256 f6b64f7028432ac1690029564610918e68e0c45b5188a97961863eadd79b17b9 --output /path/to/new-ema-50000-v1.pt --attribution 'Diffusion models from scratch; EXP004/try01; rights pending owner confirmation'
python scripts/sample.py --checkpoint /path/to/new-ema-50000-v1.pt --output-dir outputs/samples-01 --device cpu --sampler ddim --inference-steps 50 --sample-count 16 --seed 0
```

Schema v1 stores EMA tensors, architecture, schedule, training step, source
checksum, normalization, and attribution. Optimizer and RNG training state are
excluded. Loading uses `weights_only=True`. The output directory must not exist;
sampling writes `samples.pt`, `samples.png`, and a manifest with seed, environment,
checkpoint identity, and network-evaluation count. DDPM uses all schedule steps;
`--inference-steps` controls DDIM only.

The CLI uses evaluation mode, explicit RNG, and deterministic algorithms.
Repeatability tests use an untrained synthetic bundle on CPU; they do not prove
cross-device or cross-version equality. CUDA may require
`CUBLAS_WORKSPACE_CONFIG=:4096:8`. The maintenance review checked export and
structural loading, without rerunning trained-model sampling or GPU timing.
