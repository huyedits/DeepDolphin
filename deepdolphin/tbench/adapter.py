"""Terminal-Bench 4.1 adapter (official workflow).

Terminal-Bench runs an agent inside a Docker container, then executes the task's
official tests. This adapter does NOT reimplement or modify tasks/verifiers; it
drives the official workflow and records results.

IMPORTANT: Docker is required. `validate()` works without it (schema check +
dry-run); `run()` refuses without Docker and says so explicitly.
"""
from __future__ import annotations

import json
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path


class TerminalBenchUnavailable(RuntimeError):
    pass


@dataclass
class TBConfig:
    tasks_dir: str
    results_dir: str = "bench_runs/tbench"
    split: str = "dev"          # dev subset first; test only for final runs
    model: str = "Qwen/Qwen3.6-35B-A3B"


class TerminalBenchAdapter:
    def __init__(self, cfg: TBConfig):
        self.cfg = cfg
        self.tasks_dir = Path(cfg.tasks_dir)

    # -- environment ---------------------------------------------------------
    def check_environment(self) -> dict:
        docker = shutil.which("docker")
        info = {"docker": bool(docker)}
        if docker:
            try:
                out = subprocess.run(["docker", "info", "--format", "{{.ServerVersion}}"],
                                     capture_output=True, text=True, timeout=15)
                info["docker_daemon"] = out.returncode == 0
                info["docker_version"] = (out.stdout or "").strip() or None
            except Exception as e:  # noqa: BLE001
                info["docker_daemon"] = False
                info["error"] = str(e)
        return info

    def list_tasks(self) -> list[Path]:
        if not self.tasks_dir.exists():
            return []
        return sorted(p for p in self.tasks_dir.iterdir()
                      if p.is_dir() and (p / "task.yaml").exists() or p.name.endswith(".yaml"))

    # -- validation (no Docker needed) --------------------------------------
    def validate(self) -> dict:
        tasks = self.list_tasks()
        problems = []
        for t in tasks:
            y = t / "task.yaml" if t.is_dir() else t
            if not y.exists():
                problems.append(f"{t.name}: missing task.yaml")
                continue
            try:
                import yaml
                data = yaml.safe_load(y.read_text()) or {}
                for key in ("instruction", "author_name", "difficulty", "category"):
                    if key not in data:
                        problems.append(f"{t.name}: missing '{key}'")
            except Exception as e:  # noqa: BLE001
                problems.append(f"{t.name}: {type(e).__name__}: {e}")
        env = self.check_environment()
        return {"tasks": len(tasks), "problems": problems, "environment": env,
                "runnable": bool(tasks) and env.get("docker_daemon", False) and not problems}

    # -- execution (official workflow, Docker required) ----------------------
    def run(self, task_id: str, resumable: bool = True) -> dict:
        env = self.check_environment()
        if not env.get("docker_daemon"):
            raise TerminalBenchUnavailable(
                "Docker daemon not available. Terminal-Bench tasks must run in their official "
                "container environment; install/start Docker, then re-run. (This host has no "
                "Docker, so full runs are blocked here.)")
        task = self.tasks_dir / task_id
        if not task.exists():
            raise FileNotFoundError(task)
        out = Path(self.cfg.results_dir); out.mkdir(parents=True, exist_ok=True)
        rec_path = out / f"{task_id}.json"
        if resumable and rec_path.exists():
            return json.loads(rec_path.read_text())
        # Official workflow is driven by the `tb` CLI (terminal-bench package).
        # This adapter records versions and shells out to the official runner.
        tb = shutil.which("tb") or shutil.which("terminal-bench")
        if not tb:
            raise TerminalBenchUnavailable(
                "official Terminal-Bench CLI (`tb`) not installed. "
                "Install terminal-bench and run it with your agent adapter.")
        cmd = [tb, "run", "--task", task_id, "--model", self.cfg.model]
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=3600)
        rec = {"task_id": task_id, "cmd": cmd, "returncode": p.returncode,
               "stdout": p.stdout[-4000:], "stderr": p.stderr[-4000:],
               "environment": env, "model": self.cfg.model}
        rec_path.write_text(json.dumps(rec, indent=2))
        return rec