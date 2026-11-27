"""Terminal benchmark: DeepDolphin orchestration scaling.

Runs a fixed batch of subtasks through the orchestrator at several concurrency
limits and reports throughput and latency. Uses the mock engine with a small
fixed latency so concurrency is observable. Stdlib + deepdolphin only.

    python tools/bench_orchestrator.py
"""
import json
import statistics
import tempfile
import time
from pathlib import Path

from deepdolphin.db import open_db
from deepdolphin.engines import default_registry
from deepdolphin.engines.mock import MockEngine
from deepdolphin.orchestrator import ComputeBudget, Orchestrator, OrchestratorConfig

N_PARTS = 200
LATENCY_S = 0.005


def run(conc: int) -> dict:
    db_path = Path(tempfile.mkdtemp()) / "bench.db"
    db = open_db(f"sqlite:///{db_path}")
    reg = default_registry()
    reg.register("mock5", lambda: MockEngine(latency_s=LATENCY_S))
    cfg = OrchestratorConfig(max_concurrency=conc, task_timeout_s=300)
    orch = Orchestrator(db, reg, cfg, ComputeBudget(10**9, 10**9, 10**9))
    parts = [{"op": "echo", "value": i} for i in range(N_PARTS)]
    t0 = time.monotonic()
    out = orch.run("bench", {"parts": parts}, engine="mock5")
    wall = time.monotonic() - t0
    execs = db.query("SELECT count(*) AS c FROM executions")[0]["c"]
    lat = [r["resource"].wall_ms for r in out["results"]]
    db.close()
    return {"concurrency": conc, "subtasks": N_PARTS, "ok": out["ok"],
            "wall_s": round(wall, 3), "subtasks_per_s": round(N_PARTS / wall, 1),
            "ideal_s": round(N_PARTS * LATENCY_S / conc, 3),
            "efficiency": round((N_PARTS * LATENCY_S / conc) / wall, 3),
            "p50_ms": round(statistics.median(lat), 1),
            "executions_recorded": execs}


def main():
    rows = [run(c) for c in (1, 2, 4, 8)]
    print(json.dumps(rows, indent=2))
    md = ["# Terminal benchmark — DeepDolphin orchestration", "",
          f"{N_PARTS} subtasks, mock engine with {LATENCY_S*1000:.0f} ms latency each.", "",
          "| concurrency | wall (s) | subtasks/s | ideal (s) | efficiency | p50 latency (ms) | executions recorded |",
          "|---|---|---|---|---|---|---|"]
    for r in rows:
        md.append(f"| {r['concurrency']} | {r['wall_s']} | {r['subtasks_per_s']} | {r['ideal_s']} | "
                  f"{r['efficiency']*100:.0f}% | {r['p50_ms']} | {r['executions_recorded']} |")
    md += ["", "Efficiency = ideal wall / actual wall (1.0 = perfect scaling). "
           "Every subtask produces an execution + resource_usage + result row, so the "
           "DB write path is included in the timing."]
    (Path(__file__).parent / "BENCH_ORCHESTRATOR.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()