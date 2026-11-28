"""DART v2 milestone 1: data, oracle, and slotless rollout plumbing."""
from __future__ import annotations

import random


def test_chain_oracle_matches_generated_results():
    from deepdolphin.v2 import latent_rollout as V
    rng = random.Random(3)
    for L in range(2, 41):
        for _ in range(5):
            start, ops, vals, res = V.make_chain(rng, L)
            toks = V.problem_tokens(start, ops, vals)
            assert V.oracle_steps(toks) == res


def test_batch_shapes_and_padding():
    from deepdolphin.v2 import latent_rollout as V
    prob, pmask, target = V.make_batch(random.Random(0), 8, [2, 6], "cpu")
    assert prob.shape[0] == target.shape[0] == 8
    import torch
    assert pmask.dtype == torch.bool
    assert prob.dtype == target.dtype == torch.long
    assert (prob[pmask] == V.PAD).all()


def test_slotless_generation_has_no_slot_cap():
    import torch
    from deepdolphin.v2 import latent_rollout as V
    torch.manual_seed(0)
    m = V.LatentRollout(d=32, heads=2, enc_layers=1, dec_layers=1).eval()
    prob, pmask, _ = V.make_batch(random.Random(1), 4, [3], "cpu")
    ys = m.generate(prob, pmask, max_len=12)
    assert ys.shape[0] == 4
    assert 1 <= ys.shape[1] <= 12
