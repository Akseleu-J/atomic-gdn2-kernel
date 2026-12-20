# Production contract of the inference kernels

> **Draft for 0.4.0.** Targets accepted 2026-12-20. Unchecked items are not evidence of anything.

## Target shape

18 layers, width 2304, 16 heads, head dimension 128, chunk 128. Batch rows are independent sessions.

## Service objectives, one TPU v5e chip

| Metric | Target | Measured (random weights, NB18) |
|---|---|---|
| Decode p99 per token, 1 session | 10 ms | 5.0 ms |
| Decode p99 per token, 32 sessions | 15 ms | 8.0 ms |
| Decode p99 per token, 128 sessions | 25 ms | 15.9 ms |
| Prefill | 30,000 tokens/s | 33,000-39,000 |
| State per session | 18 MB (float32) | 18 MB |
| Output against the float64 reference, real weights | relative L2 at most 1e-3 | not measured |

## Behaviour

1. **Domain.** `g` in [-g_max, 0]; positive values are clamped to 0, values below -g_max raise in prefill. `b` and `w` in (0, 1).
2. **Documents.** A boundary token starts its document. A boundary inside a full chunk raises; in the tail (tokens after the last full
   chunk) any boundary is accepted. `h0` belongs to the first document of each row.
3. **Compilation.** `decode_step` and `chunk_forward_inference` work under `jax.jit`. Traced inputs skip the boundary and domain checks: call
   `check_document_boundaries` on the host first.
4. **Precision.** float32 compute; bfloat16 is available for state storage. For inference use `wy_eps=0`.
5. **Non-finite values.** NaN and Inf in state or output are replaced by zero, so the affected row restarts clean.
6. **Stability.** `stability_tau` caps the Frobenius norm of the state per head; off by default.
7. **Raw gates.** `fuse_prologue=True` takes raw projections and computes `g = -exp(a_log) * softplus(g + dt_bias)`.

## Release checklist

- [x] Serving modes compiled on TPU with correctness gates (`evidence/v04-tpu-campaign-20261129`)
- [x] Gradients accurate up to g = -5 with the default config
- [x] Service objectives on the full depth, random weights
- [ ] Published checkpoint against an external reference; range of its gates
- [ ] Drift of a bfloat16 state over long sequences
- [ ] Soak test: 8 hours without a break, then resume from a saved state; no memory growth, no non-finite values, sessions isolated
