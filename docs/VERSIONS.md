# Version map

The supported range is `jax>=0.11.1,<0.13`, Python 3.12+ (pyproject.toml). Only the combinations below were actually run;
a range is not a test result.

| Environment | jax / jaxlib | other | What ran |
|---|---|---|---|
| CPU CI (`constraints-ci.txt`) | 0.11.2 | numpy 2.1.0, scipy 1.15.0, flax 0.12.9, optax 0.2.8; Python 3.12, 3.13 | unit, interpret-mode Pallas, `tests` (not slow) |
| TPU v5e (Kaggle campaigns) | 0.11.1 | libtpu 0.0.46.1 | kernel gates and timings in `evidence/` |
| TPU v5e-1 (Colab, December 2026) | 0.11.2 | libtpu 0.0.48.1, numpy 2.1.3; Python 3.13 | presets, full test suite, training steps, inference |
| Local development | 0.12.0.1 | numpy 2.5.4, scipy 1.18.1, flax 0.12.9, optax 0.2.9; Python 3.12 | T20 (hybrid contract), T21 (public API) |

Not yet run: jax 0.12.x on TPU.
`jax.experimental.enable_x64` no longer exists in jax 0.12; tests use `jax.enable_x64(True)`.

## Release artifacts

Each CI run builds the wheel, installs it into a clean environment, imports it, and uploads the wheel and a
CycloneDX SBOM (`tools/make_sbom.py`, runtime dependency closure with installed versions, wheel SHA-256).
The SBOM lists what was installed in CI, not every version the range allows.

## Publishing

`publish.yml` (GitHub release) and `publish-testpypi.yml` (manual) run the secret scan and `tests` with the pinned
versions before building, check the wheel in a clean environment, and publish through PyPI Trusted Publishing (OIDC,
no stored token). One-time setup that only the project owner can do: on pypi.org and test.pypi.org add a pending
trusted publisher for project `atomic-gdn2-kernels`, repository `Akseleu-J/atomic-gdn2-kernels`, workflow `publish.yml` / `publish-testpypi.yml`, environment `pypi` /
`testpypi`; create those two environments in the repository settings (add a required reviewer for `pypi`). Until then
the publish job fails at the credential exchange and nothing is uploaded.
