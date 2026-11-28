"""Procedural object/scene reasoning tasks with a deterministic oracle.

Why this exists
---------------
DART v1.0.0 is a frozen chain-arithmetic model. To study reasoning about
*objects* without touching DART or its published results, this module generates
2D scenes (grid + object table) and asks questions that require binding object
properties to positions: counting, relative position, nearest object, cell
lookup, and same-row/above relations.

Every task is produced from a seed by a deterministic procedure, and every
answer is computed by the oracle from the scene, never by a model. Fresh seeds
are drawn for evaluation, so individual evaluation instances cannot have been
seen in training. That is a property of the protocol, not a claim that a model
cannot learn the distribution.
"""
from __future__ import annotations

import hashlib
import json
import random

SHAPES = ("circle", "square", "triangle", "star")
COLORS = ("red", "blue", "green", "yellow")
SIZES = ("small", "large")

# Held out from training, used only by the compositional probe: the model sees
# both words separately but never this pairing.
HELD_OUT_PAIR = ("star", "yellow")

DIFFICULTIES = {
    # grid, n_objects, whether size is used in descriptions
    "easy": {"grid": 6, "n": 3, "size": False},
    "medium": {"grid": 8, "n": 5, "size": False},
    "hard": {"grid": 10, "n": 7, "size": True},
}

QTYPES = ("count_shape", "count_color", "cell_at", "nearest", "left_of",
          "above", "same_row")

# Seed bands keep the splits disjoint by construction.
TRAIN_BAND = (1_000_000, 1_999_999)
VAL_BAND = (2_000_000, 2_999_999)
EVAL_BAND = (3_000_000, 3_999_999)


def _fingerprint(task: dict) -> str:
    canon = json.dumps({
        "grid": task["grid_size"],
        "objects": sorted((o["id"], o["shape"], o["color"], o["size"], o["row"], o["col"])
                          for o in task["objects"]),
        "question": task["question"],
    }, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canon.encode()).hexdigest()[:16]


def _place(rng, grid, n, use_size, forbidden_pairs=()):
    """Place n objects with property tuples unique at the difficulty's level.

    Unique tuples make every description resolvable (no ambiguous scenes), which
    is what lets the oracle answer with a single deterministic value.
    """
    cells = [(r, c) for r in range(grid) for c in range(grid)]
    rng.shuffle(cells)
    if use_size:
        combos = [(s, c, z) for s in SHAPES for c in COLORS for z in SIZES
                  if (s, c) not in forbidden_pairs]
    else:
        combos = [(s, c) for s in SHAPES for c in COLORS
                  if (s, c) not in forbidden_pairs]
    if n > len(combos):
        raise ValueError(f"cannot place {n} unique objects (max {len(combos)})")
    chosen = rng.sample(combos, n)
    objs = []
    for i, combo in enumerate(chosen):
        r, c = cells[i]
        shape, color = combo[0], combo[1]
        size = combo[2] if use_size else rng.choice(SIZES)
        objs.append({"id": i, "shape": shape, "color": color,
                     "size": size, "row": r, "col": c})
    rng.shuffle(objs)
    for i, o in enumerate(objs):
        o["id"] = i
    return objs


def _matches(o, desc: dict) -> bool:
    return all(o[k] == v for k, v in desc.items())


def _descriptor(obj, objects, use_size: bool) -> str | None:
    """Shortest uniquely-identifying description of ``obj``."""
    # colour-first reads naturally ("yellow circle"); shape alone is tried first
    # so easy scenes stay terse.
    order = [("shape",), ("color", "shape"), ("color", "shape", "size")] if use_size \
        else [("shape",), ("color", "shape")]
    for fields in order:
        desc = {k: obj[k] for k in fields}
        if sum(_matches(o, desc) for o in objects) == 1:
            return " ".join(obj[k] for k in fields)
    return None


def _render(task: dict) -> str:
    g = task["grid_size"]
    cells = [["." for _ in range(g)] for _ in range(g)]
    for o in task["objects"]:
        cells[o["row"]][o["col"]] = str(o["id"])
    lines = ["grid", str(g), str(g), "|"]
    for row in cells:
        lines.extend(row)
        lines.append("|")
    lines.append("objects")
    for o in sorted(task["objects"], key=lambda x: x["id"]):
        lines.extend([str(o["id"]), o["color"], o["shape"], o["size"]])
    lines.extend(["question"] + task["question"].replace("?", "").replace(".", "").split())
    return " ".join(lines)


def _make_once(rng, difficulty: str, compositional: bool) -> dict:
    cfg = DIFFICULTIES[difficulty]
    g, n, use_size = cfg["grid"], cfg["n"], cfg["size"]
    if compositional:
        # n-1 ordinary objects + one held-out pairing, and a relation question
        # that must resolve the pairing's position.
        others = _place(rng, g, max(2, n - 1), use_size,
                        forbidden_pairs={HELD_OUT_PAIR})
        cells = [(r, c) for r in range(g) for c in range(g)
                 if all((r, c) != (o["row"], o["col"]) for o in others)]
        rng.shuffle(cells)
        target = {"id": 0, "shape": HELD_OUT_PAIR[0], "color": HELD_OUT_PAIR[1],
                  "size": rng.choice(SIZES), "row": cells[0][0], "col": cells[0][1]}
        objects = others + [target]
        rng.shuffle(objects)
        for i, o in enumerate(objects):
            o["id"] = i
        target = next(o for o in objects if (o["shape"], o["color"]) == HELD_OUT_PAIR)
        qtype = rng.choice(["left_of", "above", "same_row"])
    else:
        # the held-out pairing is reserved for the compositional probe
        objects = _place(rng, g, n, use_size, forbidden_pairs={HELD_OUT_PAIR})
        qtype = rng.choice(QTYPES)

    if qtype in ("left_of", "above", "same_row"):
        if len(objects) < 2:
            return None
        if compositional:
            # the held-out pairing must be one of the two objects asked about
            rest = [o for o in objects if o is not target]
            partner = rng.choice(rest)
            a, b = ((target, partner) if rng.random() < 0.5 else (partner, target))
        else:
            a, b = rng.sample(objects, 2)
        def describe(o):
            if compositional and o is target:
                return f"{o['color']} {o['shape']}"   # force both held-out words
            return _descriptor(o, objects, use_size)

        da, db = describe(a), describe(b)
        if not da or not db:
            return None
        if qtype == "left_of":
            question = f"is the {da} left of the {db}?"
            answer = "yes" if a["col"] < b["col"] else "no"
        elif qtype == "above":
            question = f"is the {da} above the {db}?"
            answer = "yes" if a["row"] < b["row"] else "no"
        else:
            question = f"are the {da} and the {db} in the same row?"
            answer = "yes" if a["row"] == b["row"] else "no"

    elif qtype == "cell_at":
        r, c = rng.randrange(g), rng.randrange(g)
        hit = next((o for o in objects if o["row"] == r and o["col"] == c), None)
        question = f"what is at row {r} column {c}?"
        answer = str(hit["id"]) if hit else "none"

    elif qtype == "count_shape":
        shape = rng.choice(SHAPES)
        question = f"how many {shape} objects are there?"
        answer = str(sum(o["shape"] == shape for o in objects))

    elif qtype == "count_color":
        color = rng.choice(COLORS)
        question = f"how many {color} objects are there?"
        answer = str(sum(o["color"] == color for o in objects))

    elif qtype == "nearest":
        r, c = rng.randrange(g), rng.randrange(g)
        ranked = sorted(objects, key=lambda o: (abs(o["row"] - r) + abs(o["col"] - c), o["id"]))
        d0 = abs(ranked[0]["row"] - r) + abs(ranked[0]["col"] - c)
        if len(ranked) > 1:
            d1 = abs(ranked[1]["row"] - r) + abs(ranked[1]["col"] - c)
            if d1 == d0:                      # ambiguous without a tie rule
                return None
        question = f"which object is closest to row {r} column {c}? answer its id."
        answer = str(ranked[0]["id"])
    else:
        return None

    task = {
        "seed": None, "difficulty": difficulty, "grid_size": g,
        "objects": objects, "question": question, "answer": answer,
        "qtype": qtype, "compositional": compositional,
        "grid": None, "id": None, "fingerprint": None, "context": None,
    }
    g_cells = [["." for _ in range(g)] for _ in range(g)]
    for o in objects:
        g_cells[o["row"]][o["col"]] = str(o["id"])
    task["grid"] = [" ".join(row) for row in g_cells]
    task["context"] = _render(task)
    return task


def make_task(seed: int, difficulty: str = "medium", compositional: bool = False) -> dict:
    """Deterministic task for ``seed``; retries internally on ambiguous draws."""
    rng = random.Random(f"scene:{seed}:{difficulty}:{int(compositional)}")
    for _ in range(200):
        t = _make_once(rng, difficulty, compositional)
        if t is None:
            continue
        t["seed"] = seed
        t["id"] = f"scn-{seed}"
        t["fingerprint"] = _fingerprint(t)
        return t
    raise RuntimeError(f"could not build a task for seed={seed} diff={difficulty}")


def fresh_seeds(band=EVAL_BAND, n=1, rng=None) -> list[int]:
    """Draw n distinct seeds from a band. Default source is OS entropy."""
    rng = rng or random.SystemRandom()
    lo, hi = band
    out = set()
    while len(out) < n:
        out.add(rng.randrange(lo, hi + 1))
    return sorted(out)


def oracle_answer(task: dict) -> str:
    """Recompute the answer from the scene, ignoring the stored answer."""
    objs, q = task["objects"], task["question"]
    g = task["grid_size"]
    if q.startswith("how many "):
        word = q.split()[2]
        key = "shape" if word in SHAPES else "color"
        return str(sum(o[key] == word for o in objs))
    if q.startswith("what is at row "):
        parts = q.replace("?", "").split()
        r, c = int(parts[4]), int(parts[6])
        hit = next((o for o in objs if o["row"] == r and o["col"] == c), None)
        return str(hit["id"]) if hit else "none"
    if q.startswith("which object is closest"):
        parts = q.replace("?", "").split()
        r, c = int(parts[6]), int(parts[8])
        return str(min(objs, key=lambda o: (abs(o["row"] - r) + abs(o["col"] - c), o["id"]))["id"])

    def find(desc_words):
        """Resolve a description ('circle red') to the unique scene object."""
        cands = [o for o in objs
                 if all(o[("shape" if w in SHAPES else
                           "color" if w in COLORS else "size")] == w
                        for w in desc_words)]
        if len(cands) != 1:
            raise ValueError(f"ambiguous description {desc_words}: {len(cands)} matches")
        return cands[0]

    if q.startswith("is the ") and " left of " in q:
        body = q[len("is the "):-1]
        a, b = body.split(" left of the ")
        return "yes" if find(a.split())["col"] < find(b.split())["col"] else "no"
    if q.startswith("is the ") and " above " in q:
        body = q[len("is the "):-1]
        a, b = body.split(" above the ")
        return "yes" if find(a.split())["row"] < find(b.split())["row"] else "no"
    if q.startswith("are the "):
        body = q[len("are the "):].split(" in the same row")[0]
        a, b = body.split(" and the ")
        return "yes" if find(a.split())["row"] == find(b.split())["row"] else "no"
    raise ValueError(f"unrecognised question: {q}")


def validate(task: dict) -> None:
    """Raise if the stored answer disagrees with the oracle or geometry is bad."""
    assert oracle_answer(task) == task["answer"], (task["id"], task["question"])
    g = task["grid_size"]
    seen = set()
    for o in task["objects"]:
        assert 0 <= o["row"] < g and 0 <= o["col"] < g
        assert (o["row"], o["col"]) not in seen
        seen.add((o["row"], o["col"]))


def sample_text(task: dict) -> str:
    return (f"seed={task['seed']} difficulty={task['difficulty']} qtype={task['qtype']}\n"
            + "\n".join(task["grid"]) + "\n"
            + "objects: " + ", ".join(f"{o['id']}={o['color']} {o['shape']} {o['size']}"
                                      for o in sorted(task["objects"], key=lambda x: x["id"]))
            + f"\nquestion: {task['question']}\nanswer: {task['answer']}")