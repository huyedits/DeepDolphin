"""Procedural scene reasoning: oracle, splits, anti-memorisation, model plumbing."""
from __future__ import annotations

from deepdolphin.scenes import benchmark, generator as G, model as M


def test_generator_is_deterministic_and_oracle_agrees():
    for d in G.DIFFICULTIES:
        for seed in range(40):
            a = G.make_task(seed, d)
            b = G.make_task(seed, d)
            assert a["fingerprint"] == b["fingerprint"]
            assert a["question"] == b["question"]
            G.validate(a)
            assert G.oracle_answer(a) == a["answer"]
            assert G.make_task(seed + 1, d)["fingerprint"] != a["fingerprint"]


def test_descriptions_identify_exactly_one_object():
    for d in G.DIFFICULTIES:
        for seed in range(60):
            t = G.make_task(seed, d)
            for o in t["objects"]:
                desc = G._descriptor(o, t["objects"], G.DIFFICULTIES[d]["size"])
                assert desc is not None
                matches = [x for x in t["objects"]
                           if all(x[k] == v for k, v in
                                  ((("shape" if w in G.SHAPES else
                                     "color" if w in G.COLORS else "size"), w)
                                   for w in desc.split()))]
                assert matches == [o]


def test_compositional_pair_is_held_out_and_always_asked():
    for seed in range(60):
        t = G.make_task(seed, "medium", compositional=True)
        assert any((o["shape"], o["color"]) == G.HELD_OUT_PAIR for o in t["objects"])
        assert "yellow star" in t["question"]
    for seed in range(200):
        t = G.make_task(seed, "medium")
        assert all((o["shape"], o["color"]) != G.HELD_OUT_PAIR for o in t["objects"])


def test_seed_bands_are_disjoint_and_fresh_draws_land_in_eval_band():
    assert G.TRAIN_BAND[1] < G.VAL_BAND[0]
    assert G.VAL_BAND[1] < G.EVAL_BAND[0]
    seeds = G.fresh_seeds(n=25)
    assert len(set(seeds)) == 25
    assert all(G.EVAL_BAND[0] <= s <= G.EVAL_BAND[1] for s in seeds)


def test_tokenizer_covers_every_scene():
    for d in G.DIFFICULTIES:
        for seed in range(80):
            for comp in (False, True):
                t = G.make_task(seed, d, compositional=comp)
                M.encode(t["context"] + " => " + t["answer"])


def test_loss_labels_are_shifted_to_predict_the_next_token():
    seq = M.example_sequence(G.make_task(3, "easy"))
    ids, labels, _ = M._batch([seq], 320)
    cut = seq.index(M.TOKEN_ID["=>"]) + 1
    assert labels[0, cut - 1].item() == seq[cut]      # predicts first answer token
    assert (labels[0, :cut - 1] == -100).all()        # nothing before the answer
    assert labels[0, cut - 1:len(seq) - 1].tolist() == seq[cut:]
    assert labels[0, len(seq) - 1] == -100            # no target beyond the end


def test_make_examples_samples_distinct_seeds():
    ex = M.make_examples(300)
    assert len({t["seed"] for t in ex}) == 300
    assert len({t["fingerprint"] for t in ex}) == 300


def test_oracle_selfcheck_and_no_contamination():
    sc = benchmark.oracle_selfcheck(n_per_difficulty=20)
    assert sc["ok"] and sc["gold"] == 1.0
    tasks, comp = benchmark.build_eval(3, 3, seed=11)
    c = benchmark.contamination(tasks + comp, n_train=300)
    assert c["fingerprint_overlap"] == 0
    assert c["eval_duplicates"] == 0


def test_model_forward_and_greedy_generation():
    import torch
    torch.manual_seed(0)
    model = M.SceneLM(d=32, layers=1).eval()
    seq = M.example_sequence(G.make_task(4, "easy"))
    ids, _, pad = M._batch([seq], 320)
    logits = model(ids, pad)
    assert logits.shape == (1, ids.size(1), len(M.VOCAB))
    out = M.answer(model, G.make_task(4, "easy"), device="cpu")
    assert isinstance(out, str)


def test_benchmark_reports_without_a_model():
    rep = benchmark.run(model_path=None, n_per_difficulty=2, compositional_n=2,
                        probe_n=2, seed=5, device="cpu", contamination_n=200)
    assert rep["main"]["n"] == 6
    assert rep["compositional"]["n"] == 2
    assert rep["contamination"]["fingerprint_overlap"] == 0
    assert "gap" in rep["memorisation_probe"] and "constant yes" in rep["baselines"]
