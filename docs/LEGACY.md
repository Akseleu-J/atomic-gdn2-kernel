# Where the first-generation port lives

`atomic_ops` (import name) was the first TPU port of the GDN-2 kernels. It is not part of `atomic-gdn2-kernel` and gets no updates. Nothing
was removed from where it was published:

| What | Where |
|---|---|
| PyPI | `pip install atomic-ops==0.2.0` (both packages) or `atomic-ops==0.1.0` (port only) |
| Last source version | [`atomic_ops/` at `2fa5fcc`](https://github.com/Akseleu-J/atomic-ops/tree/2fa5fcc91d0402baf15bf9929036f93ecd2024bf/atomic_ops) |
| Sources of 0.1.0 | [`a9bd7c5`](https://github.com/Akseleu-J/atomic-ops/tree/a9bd7c5315907d23ccf1ce6b033d46a196566888) |
| Comparison of the four implementations, October 2026 | [benchmarks](https://github.com/Akseleu-J/atomic-ops/tree/2fa5fcc91d0402baf15bf9929036f93ecd2024bf/benchmarks), [numerical audit](https://github.com/Akseleu-J/atomic-ops/tree/2fa5fcc91d0402baf15bf9929036f93ecd2024bf/numerical) |

Link to a commit or a version, not to a branch. Other projects rely on these commits of `atomic-ops`:

| Commit | Used by |
|---|---|
| [`0dbc59c`](https://github.com/Akseleu-J/atomic-ops/tree/0dbc59cf74883315d7adbebe9229c520663e0d58) | installation and training of the [Atomic-GDN2 models](https://github.com/Akseleu-J/atomic-gdn2) |
| [`a9bd7c5`](https://github.com/Akseleu-J/atomic-ops/tree/a9bd7c5315907d23ccf1ce6b033d46a196566888) | Marin, as the origin of its GDN-2 kernel |

**Licence of the port.** It follows the structure of the NVlabs GatedDeltaNet-2 reference kernels, which are distributed under the
[Nvidia Source Code License-NC](https://github.com/NVlabs/GatedDeltaNet-2/blob/main/LICENSE) (non-commercial). Read that licence
before using the port. `atomic_gdn2` is a separate implementation and does not import it.

**Moving over.** `pip uninstall atomic-ops`, then install `atomic-gdn2-kernel`: `atomic-ops` 0.2.0 also contains a module named `atomic_gdn2`,
and the two would overwrite each other. The interfaces differ:

| | `atomic_ops` | `atomic_gdn2` |
|---|---|---|
| Layout | (batch, tokens, heads, dim) | (batch, heads, tokens, dim) |
| Training call | `gdn2_forward_trainable(q, k, v, w, b, g, scale)` | `make_blr_trainable(cfg, scale)(q, k, v, w, b, g)` |
| Configuration | `KernelConfig`, `KAGGLE_*` | `make_cfg(preset=...)` |
