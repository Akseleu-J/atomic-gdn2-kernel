# Evidence

Recorded sessions behind the numbers in the README and in `docs/NUMERICS.md`. Each session keeps its own code revision and environment; a newer
session does not rerun the older ones. Revisions refer to the [`atomic-ops`](https://github.com/Akseleu-J/atomic-ops) repository, where this package was developed until 0.4.0.

| Folder | What was measured |
|---|---|
| `v06-colab-sessions-202612` | December 2026, TPU v5e-1: presets (NB13), test suite on a TPU host (NB14, NB15), training steps of every preset (NB15, NB16), full step and MFU (NB17), recomputation cost and inference (NB18), a published 1.45B checkpoint, numerical stress and a 20-minute serving loop (NB19) |
| `v06-shard-step-20261221` | Full training step of a 1.5B model on 8 chips, interconnect speed |
| `v05-colab-ab-20261213` | Choice of backward and solve options |
| `v04-shard-check-20261204` | Kernel split over 8 chips |
| `v04-numerics-20261210`, `v04-decay-ab-20261201`, `v04-edge-check-20261202` | Precision modes, strong decay, decode on XLA against Pallas |
| `v04-tpu-campaign-20261129`, `v04-vma-check-20261206`, `v03-inference-tpu` | Inference gates, sharding types |

Worker names in the NB files: `base`; `H0` = `hybrid`; `H0_spd_b4x3` = `fast`; `Hb3_spd_b4x3` = `mid`; `Hh_spd` = `precise`; `Hrc_spd_b4x3` = `lowmem`.
Known gaps: NB14 records 20 test failures of the interpreter on a TPU backend; NB15 records the four presets that did not compile before the fix checked in
NB16; in NB18 the bf16 state-drift stage ran out of host memory and five of seven 8-chip variants did not fit in memory.

Earlier records (October 2026 comparison and numerical audit) stay in [`atomic-ops`](https://github.com/Akseleu-J/atomic-ops/tree/2fa5fcc91d0402baf15bf9929036f93ecd2024bf).
