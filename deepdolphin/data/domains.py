"""Synthetic domains with executable, deterministic ground truth.

Two domains are supported for automatic verification:
  - arithmetic_chain : left-to-right chain arithmetic (oracle: exact computation)
  - blocks_world     : planning over stacks (oracle: BFS + plan execution)

Generators produce candidates; verification NEVER trusts the generator.
"""
from __future__ import annotations

import random
from collections import deque

# ----------------------------------------------------------------- arithmetic
DIFFICULTY_STEPS = {"easy": (2, 3), "medium": (4, 6), "hard": (7, 10)}
OPS = ["+", "-", "*"]


def make_arithmetic(rng: random.Random, difficulty: str) -> dict:
    lo, hi = DIFFICULTY_STEPS[difficulty]
    L = rng.randint(lo, hi)
    acc = rng.randint(0, 20)
    start = acc
    ops = []
    for _ in range(L):
        sym = rng.choice(OPS)
        for _ in range(80):
            v = rng.randint(0, 9)
            r = acc + v if sym == "+" else acc - v if sym == "-" else acc * v
            if 0 <= r <= 999:
                break
        ops.append([sym, v]); acc = r
    words = {"+": "plus", "-": "minus", "*": "times"}
    q = (f"Compute this chain left to right (do not use standard precedence): start {start}, then "
         + ", then ".join(f"{words[s]} {v}" for s, v in ops) + ". What is the final result?")
    return {"domain": "arithmetic_chain", "difficulty": difficulty,
            "problem": {"start": start, "ops": ops}, "question": q}


def solve_arithmetic(problem: dict) -> dict:
    acc = int(problem["start"]); steps = []
    for sym, v in problem["ops"]:
        acc = acc + v if sym == "+" else acc - v if sym == "-" else acc * v
        steps.append(acc)
    return {"steps": steps, "final": acc}


def verify_arithmetic(ex: dict) -> dict:
    sol = solve_arithmetic(ex["problem"])
    cand = ex.get("candidate") or {}
    got = cand.get("final")
    ok = got == sol["final"]
    steps_ok = None
    if cand.get("steps") is not None:
        steps_ok = list(cand["steps"]) == sol["steps"]
        ok = ok and steps_ok
    return {"method": "deterministic_oracle", "passed": bool(ok),
            "details": {"expected_final": sol["final"], "got_final": got,
                        "expected_steps": sol["steps"], "steps_ok": steps_ok}}


# ----------------------------------------------------------------- blocks world
BLOCKS_BY_DIFF = {"easy": 3, "medium": 4, "hard": 5}


def _state(stacks):
    return tuple(tuple(s) for s in stacks)


def _apply(state, move):
    """move = {"block": b, "to": 'table' | block}"""
    stacks = [list(s) for s in state]
    b = move["block"]
    src = next((i for i, s in enumerate(stacks) if s and s[-1] == b), None)
    if src is None:
        raise ValueError(f"block {b} not clear")
    stacks[src].pop()
    if move["to"] == "table":
        stacks[0].append(b)
    else:
        dst = next((i for i, s in enumerate(stacks) if s and s[-1] == move["to"]), None)
        if dst is None:
            raise ValueError(f"cannot place on {move['to']}")
        stacks[dst].append(b)
    return _state(stacks)


def _moves(state):
    out = []
    tops = [(i, s[-1]) for i, s in enumerate(state) if s]
    for i, b in tops:
        # to table (stack 0) if not already there
        if i != 0:
            out.append({"block": b, "to": "table"})
        for j, t in tops:
            if j != i and t != b:
                out.append({"block": b, "to": t})
    return out


def solve_blocks(initial, goal, max_depth=12):
    init = _state(initial); goal = _state(goal)
    if init == goal:
        return []
    seen = {init: None}
    q = deque([(init, [])])
    while q:
        st, plan = q.popleft()
        if len(plan) >= max_depth:
            continue
        for mv in _moves(st):
            try:
                ns = _apply(st, mv)
            except ValueError:
                continue
            if ns in seen:
                continue
            seen[ns] = True
            nplan = plan + [mv]
            if ns == goal:
                return nplan
            q.append((ns, nplan))
    return None


def make_blocks(rng: random.Random, difficulty: str) -> dict:
    n = BLOCKS_BY_DIFF[difficulty]
    blocks = [chr(ord("A") + i) for i in range(n)]
    def random_state():
        bs = blocks[:]; rng.shuffle(bs)
        stacks = [[]]
        for b in bs:
            if rng.random() < 0.55 and len(stacks) > 1:
                stacks[rng.randrange(1, len(stacks))].append(b)
            else:
                stacks.append([b])
        return stacks
    initial = random_state()
    goal = random_state()
    plan = solve_blocks(initial, goal)
    if plan is None:                     # extremely rare for n<=5; regenerate simple goal
        goal = [list(reversed(s)) for s in initial]
        plan = solve_blocks(initial, goal)
    return {"domain": "blocks_world", "difficulty": difficulty,
            "problem": {"initial": initial, "goal": goal},
            "question": f"Rearrange stacks {initial} into {goal}. Give a plan of moves.",
            "reference_plan": plan}


def verify_blocks(ex: dict) -> dict:
    plan = (ex.get("candidate") or {}).get("plan")
    if plan is None:
        return {"method": "executable_executor", "passed": False, "details": {"error": "no plan"}}
    state = _state(ex["problem"]["initial"])
    try:
        for mv in plan:
            state = _apply(state, mv)
    except Exception as e:  # noqa: BLE001
        return {"method": "executable_executor", "passed": False,
                "details": {"error": f"{type(e).__name__}: {e}"}}
    ok = state == _state(ex["problem"]["goal"])
    return {"method": "executable_executor", "passed": bool(ok),
            "details": {"final_state": [list(s) for s in state],
                        "goal": ex["problem"]["goal"], "moves": len(plan)}}


# ----------------------------------------------------------------- dispatch
DOMAINS = {"arithmetic_chain", "blocks_world"}


def generate(domain: str, rng: random.Random, difficulty: str) -> dict:
    if domain == "arithmetic_chain":
        return make_arithmetic(rng, difficulty)
    if domain == "blocks_world":
        return make_blocks(rng, difficulty)
    raise ValueError(f"unknown domain {domain}")


def verify(ex: dict) -> dict:
    d = ex.get("domain")
    if d == "arithmetic_chain":
        return verify_arithmetic(ex)
    if d == "blocks_world":
        return verify_blocks(ex)
    return {"method": "none", "passed": None, "details": {"reason": "no automatic verifier"}}