# atomic_gdn2

Gated DeltaNet-2 (GDN-2) for TPU in JAX/Pallas: differentiable training kernels, prefill and single-token decode with one
numerical contract, measured on TPU v5e.

> **Draft for 0.4.0.** Not on PyPI yet.

## Install

```bash
pip install "git+https://github.com/Akseleu-J/atomic-gdn2-kernels"      # after the repository is published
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

Prefill and decode: `chunk_forward_inference` and `decode_step`. See the [guide](docs/GUIDE.md) and [API](docs/API.md).

## Results

TPU v5e, one chip, JAX 0.11.2, head dimension 128. Sessions, raw numbers and limits: [evidence](evidence/README.md).

**Training kernel**, forward + backward, median ms:

| Preset | 1×16×4096 (batch×heads×tokens) | 1×24×8192 | Largest error vs float64* |
|---|---|---|---|
| `hybrid` (default) | 4.11 | 15.86 | 1.9e-4 |
| `mid` | 4.04 | 15.56 | 5.0e-5 |
| `fast` | 3.62 | 14.32 | 1.9e-4 |
| `precise` | 4.65 | 17.31 | 1.5e-5 |
| `lowmem` | 4.51 (34 MB of temporaries instead of 168) | 16.90 | 1.9e-4 |

\* relative L2, worst of outputs and gradients, two seeds, up to the domain edge g = -5 and nearly identical keys;
`wy_eps=0`. The training default `wy_eps=1e-3` adds about 1e-3 of bias to one gradient (`db`).

**Full training step** at the width of a 1.3B model (d=2304, 16 heads, 4 layers, 4×2048 tokens, AdamW): 199 ms, 41,000
tokens/s, MFU 0.47 (6ND over 197 TFLOP/s). The recurrence takes 17% of the step.

**Inference**, 18 layers, 1.51B parameters, random weights:

| Sessions | p50 per token | p99 | Recurrent state |
|---|---|---|---|
| 1 | 4.7 ms | 5.0 ms | 18 MB |
| 32 | 7.4 ms | 8.0 ms | 576 MB |
| 128 | 15.6 ms | 15.9 ms | 2.3 GB |

Prefill runs at 33,000–39,000 tokens/s. State size does not grow with context length.

What is not shown: multi-chip training speed, quality of a model trained with this package, other TPU generations, agreement
with published checkpoints. See [known limitations](KNOWN_LIMITATIONS.md).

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
| `atomic-gdn2-kernels` (this one) | TPU kernels: the package `atomic_gdn2` |
| [`atomic-gdn2`](https://github.com/Akseleu-J/atomic-gdn2) | language models trained with GDN-2 layers, their results and paper |
| [`atomic-ops`](https://github.com/Akseleu-J/atomic-ops) | first-generation port and the development history of these kernels |

## Coming from `atomic-ops`

This package continues `atomic_gdn2` from the [`atomic-ops`](https://github.com/Akseleu-J/atomic-ops) repository. The first-generation `atomic_ops` port is not
included; it stays available there and on PyPI. See [docs/LEGACY.md](docs/LEGACY.md).

## License and citation

MIT, see [LICENSE](LICENSE) and [NOTICE](NOTICE). To cite, use [CITATION.cff](CITATION.cff).
