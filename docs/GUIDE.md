# User guide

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

- `g` is the log-decay per token. **Training** needs `-5 <= g <= 0` (`g_max`): clamp it in the layer, the kernel does not check, and results can be
  wrong outside. **Prefill and decode** accept any `g <= 0`. In a 1.45B community checkpoint 0.1-0.8% of the gates are below -5, the lowest is -14.
- Keep `q`, `k` normalised; the numerical thresholds in `docs/NUMERICS.md` were measured with unit-norm `q`, `k`.

## Choosing a preset

| Preset | Use | Forward+backward, 16 heads × 4096 tokens, TPU v5e | Notes |
|---|---|---|---|
| `hybrid` | default | 4.08 ms | same accuracy as `base` (within 3e-6) |
| `base` | default before 2026-12-18 | 4.60 ms | three-kernel path (`fused=False`) |
| `mid` | training | 4.00 ms | confirmed in two sessions |
| `fast` | throughput | 3.55 ms | higher error at strong decay, within the T20 contract |
| `precise` | reference-grade gradients | 4.58 ms | |
| `lowmem` | memory-bound runs | 4.45 ms | 34 MB instead of 168 MB of temporaries |

Explicit keywords override the preset: `make_cfg(preset="fast", g_max=4.0)`. Numbers and the evidence behind them are
in `docs/NUMERICS.md`; the contract per preset is tested by `tests/test_hybrid_contract.py`.

## `wy_eps`

The default is `0` since 0.4.0. A positive value shrinks the triangular coupling and biases outputs and gradients by about that amount.
Earlier versions used `1e-3`; set it explicitly to continue a run that was trained with it.

## Training on several chips

```python
import jax, numpy as np
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
from atomic_gdn2 import make_cfg
from atomic_gdn2.training.sharded import init_state, make_sharded_step

mesh = Mesh(np.array(jax.devices()), ("data",))
state = init_state(mesh, jax.random.PRNGKey(0), d_model=2304, n_heads=16, d_head=128, n_layers=18, vocab=32000)
step = make_sharded_step(mesh, make_cfg(), n_heads=16, d_head=128, lr=3e-4)       # lr may be a function of the step index
ids = jax.device_put(tokens, NamedSharding(mesh, P("data")))                       # int32 (8 * chips, 2048)
state, loss, grad_norm = step(state, ids)                                          # the old state is consumed
```

`d_model` and `vocab` must be divisible by the number of chips. Communication per step does not depend on the batch, so use the largest batch
per chip that fits: 8 sequences of 2048 tokens for this model on v5e. `state.params` holds stacked layers; `unstack_layers` converts them for
`model_fwd`. The module is not part of the frozen API.

For a whole run, `training.run.fit` adds a learning-rate schedule, checkpoints and resumption:

```python
from atomic_gdn2.training.run import fit, warmup_cosine
from atomic_gdn2.training.tokens import TokenStream

stream = TokenStream(["tokens_000.npy", "tokens_001.npy"], length=2048, batch=8 * len(jax.devices()), seed=0)
fit(mesh, make_cfg(), stream, d_model=2304, n_heads=16, d_head=128, n_layers=18, vocab=32000, steps=20_000,
    lr=warmup_cosine(3e-4, warmup=2000, total=20_000), ckpt_dir="ckpt", ckpt_every=500,
    val_stream=TokenStream(["tokens_val.npy"], length=2048, batch=8 * len(jax.devices())), val_every=500)
```

A step is skipped, and logged, when its loss or gradient norm is not finite or the gradient norm is more than `spike_factor=5` times the
running mean of accepted norms.

Started again with the same arguments, it continues from the newest complete checkpoint in `ckpt_dir`, with the same batches as an
uninterrupted run. Token files are 1-D `.npy` arrays of token ids. Checkpoints work on one host only (a v5e-8 slice is one host).

## Serving a ragged batch

`atomic_gdn2.serving.ragged_step` runs one step for all scheduled requests at once: their tokens are concatenated in `(T, H, D)` arrays,
`query_start_loc` marks where each request starts, and each request reads its initial state from one slot of a `(num_slots, H, D, D)`
cache and writes its final state to another (prefix caching may use different slots). Requests of length 1 (decode) advance together by
one recurrence step; each longer request runs through the chunked prefill kernel on a window of `max_len` tokens, so a step costs about
one window per prefill request. `max_len` is static; the padded token count `T` is always a safe choice. `ragged_step_jit` is the jitted
version. The module is not part of the frozen API.

## Inference

`chunk_forward_inference(...)` for prefill (optional `h0`, `segment_ids` or `cu_seqlens` for packed documents) and
`decode_step(...)` for one token at a time. Decode runs as plain JAX ops compiled by XLA (`impl="xla"`, the default); the Pallas
kernel (`impl="pallas"`) was 2.0-3.1x slower on TPU with identical results and is kept for comparison. See `docs/PRODUCTION_CONTRACT.md` for the state and reset contract.
