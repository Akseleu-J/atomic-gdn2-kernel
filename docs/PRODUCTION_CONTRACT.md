# Production contract of the inference kernels

> **Draft for 0.4.0.** Targets accepted 2026-12-20. Unchecked items are not evidence of anything.

## Target shape

18 layers, width 2304, 16 heads, head dimension 128, chunk 128. Batch rows are independent sessions.

## Service objectives, one TPU v5e chip

| Metric | Target | Measured (1.45B checkpoint, NB19) |
|---|---|---|
| Decode p99 per token, 1 session | 10 ms | 9.3 ms |
| Decode p99 per token, 32 sessions | 15 ms | 11.9 ms |
| Decode p99 per token, 128 sessions | 25 ms | 22.0 ms |
| Prefill | 30,000 tokens/s | 37,000 |
| State per session | 20 MB (float32, with convolution caches) | 19 MB |
| Output against the float64 reference, real weights | relative L2 at most 1e-3 | 2e-5 (float32 dense products); 4e-3 with default bf16 dense products |
| Loss against the reference | 1e-3 | 2e-6; 3e-4 with bf16 dense products |

## Behaviour

1. **Domain.** Any `g <= 0`; positive values are clamped to 0. `b` and `w` in (0, 1).
2. **Documents.** A boundary token starts its document. A boundary inside a full chunk raises; in the tail (tokens after the last full
   chunk) any boundary is accepted. `h0` belongs to the first document of each row.
3. **Compilation.** `decode_step` and `chunk_forward_inference` work under `jax.jit`. Traced inputs skip the boundary check: call
   `check_document_boundaries` on the host first.
4. **Precision.** float32 compute; bfloat16 is available for state storage. `wy_eps` must be 0.
5. **Non-finite values.** NaN and Inf in state or output are replaced by zero, so the affected row restarts clean.
6. **Stability.** `stability_tau` caps the Frobenius norm of the state per head; off by default.
7. **Raw gates.** `fuse_prologue=True` takes raw projections and computes `g = -exp(a_log) * softplus(g + dt_bias)`.

## Release checklist

- [x] Serving modes compiled on TPU with correctness gates (`evidence/v04-tpu-campaign-20261129`)
- [x] Gradients accurate up to g = -5 with the default config
- [x] Service objectives on the full depth, random weights
- [x] A checkpoint trained by others against a float64 recurrence; range of its gates (NB19)
- [ ] The same checkpoint against the software it was trained with
- [x] Drift of a bfloat16 state over 2048 tokens: measured, outside the output target (NB19)
- [x] Soak pilot: 20 minutes, 3.2 million tokens, 32 sessions: no growth of device memory, no non-finite values, the probe session identical in
  all 391 repeats, restore from disk bitwise equal (NB19)
- [ ] Soak test: 8 hours without a break, then resume from a saved state; no memory growth, no non-finite values, sessions isolated
