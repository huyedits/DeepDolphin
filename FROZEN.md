# Frozen — DART v1.0.0

**Status:** frozen validated research prototype. **Date:** 2026-11-28.
**No further training, weight changes, or architecture changes.**

This artifact is versioned for reproducibility only. It is a research prototype
scoped to synthetic chain arithmetic; it is **not** a general-purpose reasoning
model and must not be used in production.

## Frozen checkpoints (sha256, 16 hex)

| safetensors | sha256 | pt (compatibility) | sha256 |
|---|---|---|---|
| `checkpoints/hybrid_long2.safetensors` | `232840e19e0a473e` | `checkpoints/hybrid_long2.pt` | `df93f46aa6129e82` |
| `checkpoints/dec_long.safetensors` | `f8b0d1497cffa858` | `checkpoints/dec_long.pt` | `19876169aa2c880b` |
| `checkpoints/sim_long.safetensors` | `02463b18f9e8ed19` | `checkpoints/sim_long.pt` | `f1fa97158f03c499` |
| `legacy/hybrid_gpu.safetensors` | `33fd08a89e622d97` | `legacy/hybrid_gpu.pt` | `6ab72aefc9e0ec37` |
| `legacy/sim_full.safetensors` | `005de5a2ad5c0a2a` | `legacy/sim_full.pt` | `f768e2c10d4af78a` |
| `legacy/planreq_dec_v2_3k.safetensors` | `2d8ab749da83babc` | `legacy/planreq_dec_v2_3k.pt` | `a084e851666a2825` |

## Reference measurements (frozen)

- Benchmark: `bench.py` → `bench_results.json` / `.md` (5 seeds, n=256, exact-match).
- ID 2–10: full DART **0.801 ± 0.020**, simulator-only 0.849 ± 0.024.
- OOD 11–14: full DART 0.013 ± 0.004 (extrapolation unsolved).

Any change after this tag is a new version, not v1.0.0.