# Known limitations

## Scope of the measurements

- One TPU v5e chip, head dimension 128, 16 and 24 heads, up to 8192 tokens per call. Other TPU generations and head dimensions are not
  measured. CPU runs use the Pallas interpreter and say nothing about speed.
- Multi-chip: splitting batch and heads over 8 chips gives bit-identical results for the kernel alone. The full step
  was timed on 8 chips in one session of 26 steps per variant; nothing larger than 8 chips has been run. `training/sharded.py` is a rewrite
  of the timed code, checked on virtual CPU devices only. Checkpoints (`training/checkpoint.py`) are single-host only and store full arrays (about 18 GB with AdamW for 1.5B parameters); the token stream does not mask document boundaries.
- Full-step numbers use synthetic tokens. One checkpoint trained by others has been compared (evidence, NB19), against our own float64
  recurrence, not against the software it was trained with. Results of models trained with an earlier revision are in [Atomic-GDN2](https://github.com/Akseleu-J/atomic-gdn2).
- A timing session runs on one machine. Differences below about 1% are not resolved.

## Inputs

- Training needs `g` in [-5, 0]: the layer must clamp it, the kernel does not check. Prefill and decode accept any `g <= 0`.
- The number of tokens in a training call must be divisible by 128. Inference accepts any length.
- Document boundaries inside a full chunk are rejected.
- Values above `clip=1e4` are clipped and non-finite values are replaced by zero.

## Numerics

- `wy_eps` is 0 by default since 0.4.0. No long training run has been made with the new default yet.
- A bfloat16 state drifts: after 2048 tokens the hidden layer differs by 1.7% and the state by 5-10%, while the loss changes by 4e-4. Use float32
  unless memory forces otherwise.
- Nearly identical keys with zero decay are the hardest case: up to 1.9e-4 with the default preset, 1.5e-5 with `precise`.
- Do not set `jax_default_matmul_precision="highest"` globally: dense layers of the model then run about 3.5 times slower.
- Five test modules run on the CPU device even on a TPU host, because the Pallas interpreter does not reach their tolerances on a TPU backend.
- **First AdamW step.** Two defects that flipped gradient signs were fixed in 0.4.0-alpha.6 and alpha.7. On CPU, with g = -5, 12 of 5.9 million
  signs still differ from float64. In the October 2026 audit of an older version, parameter updates differed from another implementation for
  seeds 0 and 1; that case has not been re-run on TPU with the fixes. Details: [audit](https://github.com/Akseleu-J/atomic-ops/tree/2fa5fcc91d0402baf15bf9929036f93ecd2024bf/numerical).
