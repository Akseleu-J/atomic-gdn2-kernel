# Contributing

```bash
pip install -c constraints-ci.txt -e ".[dev]"
pre-commit install
pytest -m "not slow"          # CPU, Pallas interpreter
ruff check .
```

- A change to a kernel or to a default needs an error measurement against the float64 reference (`docs/NUMERICS.md`) and, for speed claims, two
  TPU sessions with the order of variants reversed. Add both to `evidence/`.
- A change to exported names, signatures or config fields needs a CHANGELOG entry and an update of `tests/test_public_api.py`.
- CPU tests do not show that a kernel compiles on TPU. Say in the pull request what was run and where.
