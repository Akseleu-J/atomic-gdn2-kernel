# User guide (draft for 1.0.0)

Layout is `(batch, heads, sequence, head_dim)`; `head_dim` is 128; the sequence length is a multiple of the chunk size
`bt` (128 by default). The snippet below ran on CPU in interpret mode (`interpret=True`); on TPU drop that argument.

```python
import math
import jax, jax.numpy as jnp
from atomic_gdn2 import make_cfg, make_blr_trainable

cfg = make_cfg(preset="mid")                  # see "Choosing a preset"; add interpret=True on CPU
fn = make_blr_trainable(cfg, 1 / math.sqrt(128))
q, k, v, w, b, g, h0 = ...                     # q,k: L2-normalised; w,b in (0,1); g <= 0; h0: (B, H, D, D) float32
o, h_final = fn(q, k, v, w, b, g, h0)
grads = jax.grad(lambda *a: sum(jnp.sum(t ** 2) for t in fn(*a)), argnums=range(7))(q, k, v, w, b, g, h0)
```

## Input domain

- `g` is the log-decay per token and must be `<= 0`. The supported strong-decay range is `|g| <= g_max` (5 for the
  default `bs2` of the trained models, `g_max = 160 / bs2`). Larger magnitudes are clipped by the kernel
  (`clip`), which changes the semantics.
- Keep `q`, `k` normalised; the numerical thresholds in `docs/NUMERICS.md` were measured with unit-norm `q`, `k`.
- The limit applies to training. Prefill and decode accept any `g <= 0`. In a 1.45B community checkpoint 0.1-0.8% of the gates are below -5,
  the lowest is -14.

## Choosing a preset

| Preset | Use | Forward+backward, 16x4096, TPU v5e | Notes |
|---|---|---|---|
| `hybrid` | default | 4.08 ms | same accuracy as `base` (within 3e-6) |
| `base` | default before 2026-12-18 | 4.60 ms | three-kernel path (`fused=False`) |
| `mid` | training | 4.00 ms | confirmed in two sessions |
| `fast` | throughput | 3.55 ms | higher error at strong decay, within the T20 contract |
| `precise` | reference-grade gradients | 4.58 ms | |
| `lowmem` | memory-bound runs | 4.45 ms | 34 MB instead of 168 MB of temporaries |

Explicit keywords override the preset: `make_cfg(preset="fast", wy_eps=0.0)`. Numbers and the evidence behind them are
in `docs/NUMERICS.md`; the contract per preset is tested by `tests/test_hybrid_contract.py`.

## `wy_eps`

The default is `0` since 0.4.0. A positive value shrinks the triangular coupling and biases outputs and gradients by about that amount.
Earlier versions used `1e-3`; set it explicitly to continue a run that was trained with it.

## Inference

`chunk_forward_inference(...)` for prefill (optional `h0`, `segment_ids` or `cu_seqlens` for packed documents) and
`decode_step(...)` for one token at a time. Decode runs as plain JAX ops compiled by XLA (`impl="xla"`, the default); the Pallas
kernel (`impl="pallas"`) was 2.0-3.1x slower on TPU with identical results and is kept for comparison. See `docs/PRODUCTION_CONTRACT.md` for the state and reset contract.
