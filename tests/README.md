# Tests

All run on CPU with the Pallas interpreter: `pytest -m "not slow"`. Documents refer to some gates by number:

| Gate | File |
|---|---|
| T1 | `test_finite_diff.py` |
| T2 | `test_domain.py` |
| T3 | `test_canary.py` |
| T4 | `test_phantom_params.py` |
| T5 | `test_grad_vs_reference.py` |
| T6 | `test_train_smoke.py` |
| T9 | `test_package.py` |
| T10 | `test_domain_edge.py` |
| T11 | `test_shard_map.py` |
| T12 | `test_precision_modes.py` |
| T13 | `test_zero_decay.py` |
| T14 | `test_numerics_contract.py` |
| T15 | `test_btl_underflow.py` |
| T16 | `test_fused_forward.py` |
| T17 | `test_recompute_backward.py` |
| T18 | `test_math_opts.py` |
| T19 | `test_backward_knobs.py` |
| T20 | `test_hybrid_contract.py` |
| T21 | `test_public_api.py` |
| T22 | `test_global_precision.py` |
| T23 | `test_sharded_training.py` |
| T24 | `test_training_resume.py` |
| T25 | `test_serving.py` |

Compiled kernels are checked on a TPU against a float64 reference in separate sessions; results are in `evidence/`.
