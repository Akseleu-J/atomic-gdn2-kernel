# atomic_gdn2

Gated DeltaNet-2 (GDN-2) for TPU in JAX/Pallas: differentiable training kernels, prefill and single-token decode with one
numerical contract, measured on TPU v5e.

> **0.4.0, beta.** Interfaces may still change before 1.0.0.

## Install

```bash
pip install atomic-gdn2-kernel
pip install "atomic-gdn2-kernel[training]"                     # adds optax for training/train.py
pip install -e ".[dev]"                                          # from a checkout
```

The import name is `atomic_gdn2`. Python 3.12+, `jax>=0.11.1,<0.13`. On CPU the kernels run in the Pallas interpreter: correct, slow, good for tests.

## Use

```python
import math
import jax.numpy as jnp
from atomic_gdn2 import make_cfg, make_blr_trainable

fn = make_blr_trainable(make_cfg(), 1.0 / math.sqrt(128))
shape = (1, 2, 256, 128)                     # batch, heads, tokens, head dimension; tokens divisible by 128
q, k, v = (0.01 * jnp.ones(shape) for _ in range(3))
w = b = 0.5 * jnp.ones(shape)                # write and erase gates in (0, 1)
g = -0.05 * jnp.ones(shape)                  # log-decay per token, in [-5, 0]
o, state = fn(q, k, v, w, b, g)              # differentiable in every input
```

Prefill and decode: `chunk_forward_inference` and `decode_step`. See the [guide](https://github.com/Akseleu-J/atomic-gdn2-kernel/blob/v0.4.0/docs/GUIDE.md) and [API](https://github.com/Akseleu-J/atomic-gdn2-kernel/blob/v0.4.0/docs/API.md).

## Results

TPU v5e, one chip, JAX 0.11.2, head dimension 128. Sessions, raw numbers and limits: [evidence](https://github.com/Akseleu-J/atomic-gdn2-kernel/blob/v0.4.0/evidence/README.md).

**Training kernel**, forward + backward, median ms:

| Preset | 1×16×4096 (batch×heads×tokens) | 1×24×8192 | Largest error vs float64* |
|---|---|---|---|
| `hybrid` (default) | 4.11 | 15.86 | 1.9e-4 |
| `mid` | 4.04 | 15.56 | 5.0e-5 |
| `fast` | 3.62 | 14.32 | 1.9e-4 |
| `precise` | 4.65 | 17.31 | 1.5e-5 |
| `lowmem` | 4.51 (34 MB of temporaries instead of 168) | 16.90 | 1.9e-4 |

\* relative L2, worst of outputs and gradients, two seeds, up to the domain edge g = -5 and nearly identical keys;
`wy_eps=0`, the default.

**Full training step** at the width of a 1.3B model (d=2304, 16 heads, 4 layers, 4×2048 tokens, AdamW): 199 ms, 41,000
tokens/s, MFU 0.47 (6ND over 197 TFLOP/s). The recurrence takes 17% of the step.

**8 chips** (v5e-8, 1.5B parameters, 18 layers, 8 sequences of 2048 tokens per chip, layers recomputed): 1887 ms, 69,400 tokens/s, MFU 0.38.
The scheme is available as [`atomic_gdn2.training.sharded`](https://github.com/Akseleu-J/atomic-gdn2-kernel/blob/v0.4.0/docs/GUIDE.md#training-on-several-chips).

**Inference** with real weights: a community-trained 1.45B GDN-2 checkpoint (18 layers, 16 heads; Apache-2.0):

| Sessions | p50 per token | p99 | Recurrent state |
|---|---|---|---|
| 1 | 8.7 ms | 9.3 ms | 19 MB |
| 32 | 11.1 ms | 11.9 ms | 617 MB |
| 128 | 21.3 ms | 22.0 ms | 2.5 GB |

Prefill runs at 37,000 tokens/s. State size does not grow with context length. Against a float64 token-by-token reference the last hidden
layer differs by 2e-5 and the loss by 2e-6 (4e-3 and 3e-4 with bfloat16 dense layers, the setting of the speed numbers); the loss on 16,384 tokens of English web text is 2.00 nats.

What is not shown here: more than 8 chips, a long training run with this version, other TPU generations, a comparison with the software that trained this checkpoint. See [known limitations](https://github.com/Akseleu-J/atomic-gdn2-kernel/blob/v0.4.0/KNOWN_LIMITATIONS.md).

## Layout

```text
atomic_gdn2/     package: fwd/ and bwd/ kernels, pipeline.py (training), inference.py, training/ (small reference model)
tests/           CPU test suite, gate index in tests/README.md
docs/            guide, API, numerical contract, production contract, versions, design notes
benchmarks/      timing scripts for a real TPU
evidence/        recorded TPU and CPU sessions behind the numbers above
tools/           secret scan, SBOM
```

## Related repositories

| Repository | Contents |
|---|---|
| `atomic-gdn2-kernel` (this one) | TPU kernels: the package `atomic_gdn2` |
| [`atomic-gdn2`](https://github.com/Akseleu-J/atomic-gdn2) | models of 307M and 334M parameters trained on TPU v5e-8 with an earlier revision of these kernels, their results and paper |
| [`atomic-ops`](https://github.com/Akseleu-J/atomic-ops) | first-generation port and the development history of these kernels |

## Coming from `atomic-ops`

This package continues `atomic_gdn2` from the [`atomic-ops`](https://github.com/Akseleu-J/atomic-ops) repository. The first-generation `atomic_ops` port is not
included; it stays available there and on PyPI. See [docs/LEGACY.md](https://github.com/Akseleu-J/atomic-gdn2-kernel/blob/v0.4.0/docs/LEGACY.md).

## License and citation

MIT, see [LICENSE](https://github.com/Akseleu-J/atomic-gdn2-kernel/blob/v0.4.0/LICENSE) and [NOTICE](https://github.com/Akseleu-J/atomic-gdn2-kernel/blob/v0.4.0/NOTICE). To cite, use [CITATION.cff](https://github.com/Akseleu-J/atomic-gdn2-kernel/blob/v0.4.0/CITATION.cff).
