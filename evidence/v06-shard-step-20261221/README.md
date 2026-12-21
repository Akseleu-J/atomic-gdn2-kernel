# Full training step on 8 chips (TPU v5e-8), 2026-12-21

1.507B-parameter model (d=2304, 16 heads, 18 layers, vocabulary 32000), 2048 tokens, AdamW, FP32 parameters and moments split over the chips,
bf16 weight gathers. Kernels from `atomic-ops` commit `a5a5ef8d`, JAX 0.11.2. 26 steps per row on a synthetic Markov source, median of the last 22.

| Mesh (data × model) | Sequences per chip group | Recomputation | Preset | ms per step | tokens/s | MFU (6ND) | Compiler memory estimate, GiB per chip |
|---|---|---|---|---|---|---|---|
| 8×1 | 8 | whole layer, `lax.scan` | `hybrid` | 1887 | 69,443 | 0.379 | 12.5 |
| 8×1 | 12 | whole layer | `hybrid` | 2865 | 68,622 | 0.374 | 13.5 |
| 8×1 | 6 | 15 of 18 layers | `hybrid` | 1442 | 68,171 | 0.372 | 14.6 |
| 8×1 | 4 | 12 of 18 layers | `hybrid` | 971 | 67,469 | 0.368 | 15.1 |
| 8×1 | 4 | 12 of 18 layers | `fast` | 938 | 69,848 | 0.381 | 15.1 |
| 8×1 | 2 | FFN hidden tensors | `hybrid` | 518 | 63,228 | 0.345 | 14.5 |
| 8×1 | 2 | FFN hidden tensors | `fast` | 505 | 64,916 | 0.354 | 14.4 |
| 4×2 | 8 (32 in total) | whole layer | `hybrid` | 1456 | 44,997 | 0.245 | 11.0 |

Interconnect alone, 2 GiB: all-gather 67 GB/s received per chip, reduce-scatter 43 GB/s.

One session, one machine; no data loading, checkpointing or real text. The package now contains the first row's scheme as
`atomic_gdn2.training.sharded`. That module is a rewrite of `shard_step.py`: on 8 virtual CPU devices it issues the same gathers and
reduce-scatters and gives the same losses, but its own speed on a TPU has not been measured.

`run.json` all numbers, `log.txt` the log, `shard_step.py` and `kaggle_worker.py` the code that ran (SHA-256 in `STATUS.json`).
