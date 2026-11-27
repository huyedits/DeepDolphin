# DART decoder latency regression — investigation

## Summary

The reported regression (**323.6 ms vs 134.6 ms**) was a **cold-start measurement
artifact**, not a model regression. Under identical, warmed, seeded conditions the
candidate is **137.5 ms vs stable 140.7 ms**. The accuracy "gain" was also noise
(one task). The candidate was **not promoted**; the stable checkpoint is retained.

A real inefficiency was found and optimised: the decoder runs a fixed 12
autoregressive steps (it almost never emits EOS), and decoding is ~45% of
latency. **Length-aware decoding** (stop after the L required output tokens)
lowers latency to **~105 ms (−25%)** with **identical outputs**.

## Preserved artifacts

| artifact | sha256 (16) |
|---|---|
| stable decoder `dec_long.safetensors` (frozen v1.0.0) | `f8b0d1497cffa858` |
| candidate `candidate_59770777b689.pt` | `b236d0f62b93ebc5` |

- Original candidate record (`7e44bc5d…`) and its 323.6 ms report are preserved.
- The protected suite was **not** modified; the profiler writes a read-only
  snapshot (`regression_snapshot.json`) to the output directory.
- No weights were changed; no training-data or evaluation changes.

## Root cause

1. **Cold-start bias.** The original gate measured the candidate first, and the
   first suite paid ~5.8 s of CUDA/kernel initialisation; early per-task timings
   absorbed it. Proof: an *identical* decoder (`candA`) measured **331.4 ms** on
   its first run and **134.2 ms** after the warmup fix.
2. **Accuracy was stochastic.** Diffusion sampling was unseeded. Across 5 seeds:
   stable **0.827 ± 0.028**, candidate **0.813 ± 0.018** — the candidate is not
   better.

## Changes (no task/criteria changes)

- Evaluation: seeded sampling + discard first 3 warm-up tasks (already present).
- New profiler: `tools/profile_decoder_latency.py` (cold vs warm, stage
  breakdown, decode steps, seeds, per-example, memory).
- Decode optimisation: stop after the L required tokens. Paths:
  `--decode length` in `learn evaluate`/`learn train`; app config
  `DEEPDOLPHIN_DART_DECODE=length` (default). Outputs are unchanged (verified).

## Controlled evaluation (5 seeds, warm, same hardware)

| case | weights | decode | accuracy | mean ms | median | p95 | decode steps |
|---|---|---|---|---:|---:|---:|---:|---:|
| **A** stable | frozen | standard | **0.827 ± 0.028** | 140.7 ± 2.5 | 139.3 | 147.6 | 11.97 |
| **B** candidate | candidate | standard | 0.813 ± 0.018 | 137.5 ± 1.8 | 137.2 | 143.2 | 11.86 |
| **C** optimised | candidate | length | 0.813 ± 0.018 | **105.7 ± 2.3** | 101.6 | 130.3 | 5.47 |
| (ref) stable + length | frozen | length | 0.827 | **105.1** | 100.2 | 129.0 | 5.47 |

Cold start: stable 5785 ms (first load), candidate 146 ms (already warm).
Peak VRAM: 0.14 GiB. Failures: A 4/30, B 5/30, C 5/30.

Per-category (5-seed run, seed 0): A easy 0.9 / medium 0.9 / **hard 0.8**;
B and C easy 0.9 / medium 0.9 / **hard 0.7**.

## Promotion decision

**Checkpoint promotion: failed.** The candidate does not improve accuracy and is
1 hard task worse (within noise). In the single-seed gate it also tripped a
medium-category regression (0.7 vs 0.9), so it is not promotable. **Stable
retained.** The original rejection stands.

**Inference optimisation: adopted.** Length-aware decoding reduces latency ~25%
(105 ms vs 141 ms) with identical outputs, and benefits the stable weights just
as much (stable + length = 105.1 ms, 0.827). It is an explicit, configured
system change (`DEEPDOLPHIN_DART_DECODE`), not a checkpoint promotion.

## Remaining limitations

- The protected suite has 30 tasks (10/category); a two-task difference flips a
  category by 20 pp, so per-category gates are noisy. The suite must not be
  modified; a larger protected suite is the correct long-term fix.
- Diffusion sampling is stochastic; single-seed accuracy varies by ±2–3 pp.
- The decoder never emits EOS (12 steps every task); length-aware decoding hides
  that symptom rather than fixing the EOS behaviour.
- The candidate's weights are not better; no reasoning improvement is claimed.

## Benchmark integration

`tools/profile_decoder_latency.py` is the benchmark entry point:

```bash
python tools/profile_decoder_latency.py \
  --a frozen --b <candidate.pt> --c <candidate.pt> \
  --a-mode standard --b-mode standard --c-mode length \
  --seeds 0,1,2,3,4 --out bench_runs/latency
```

It snapshots the protected suite read-only, reports cold/warm mean/median/p95,
stage breakdown, decode steps, per-category and per-example results, and writes
`profile.json`. It never writes to the frozen evaluation or training data.