# Known limitations

## Scope of the measurements

- One TPU v5e chip, head dimension 128, 16 and 24 heads, up to 8192 tokens per call. Other TPU generations and head dimensions are not
  measured. CPU runs use the Pallas interpreter and say nothing about speed.
- Multi-chip: splitting batch and heads over 8 chips gives bit-identical results for the kernel alone. Models have been trained on 8 chips,
  but the speed of a full step there has not been measured for this version.
- Full-step and inference numbers use synthetic tokens or random weights. No checkpoint trained by others has been compared
  yet. Results of models trained with an earlier revision are in [Atomic-GDN2](https://github.com/Akseleu-J/atomic-gdn2).
- A timing session runs on one machine. Differences below about 1% are not resolved.

## Inputs

- `g` must lie in [-5, 0]. Outside this range prefill raises an error, but **under `jax.jit` it cannot check and returns a wrong result without
  an error** (36% relative error in a test with gates down to -43). Clamp `g` yourself, use `make_cfg(diag="lean")` (2e-6 in the same test;
  its speed for prefill is not measured), or use `decode_step`, which is accurate for any `g <= 0`.
  Gates of a trained model can exceed the range.
- The number of tokens in a training call must be divisible by 128. Inference accepts any length.
- Document boundaries inside a full chunk are rejected.
- Values above `clip=1e4` are clipped and non-finite values are replaced by zero.

## Numerics

- `wy_eps=1e-3` (training default) biases `db` by about 1e-3. Use `wy_eps=0` for reference-grade gradients.
- Nearly identical keys with zero decay are the hardest case: up to 1.9e-4 with the default preset, 1.5e-5 with `precise`.
- Do not set `jax_default_matmul_precision="highest"` globally: dense layers of the model then run about 3.5 times slower.
- Five test modules run on the CPU device even on a TPU host, because the Pallas interpreter does not reach their tolerances on a TPU backend.
- **First AdamW step.** Two defects that flipped gradient signs were fixed in 0.4.0-alpha.6 and alpha.7. On CPU, with g = -5, 12 of 5.9 million
  signs still differ from float64. In the October 2026 audit of an older version, parameter updates differed from another implementation for
  seeds 0 and 1; that case has not been re-run on TPU with the fixes. Details: [audit](https://github.com/Akseleu-J/atomic-ops/tree/2fa5fcc91d0402baf15bf9929036f93ecd2024bf/numerical).
