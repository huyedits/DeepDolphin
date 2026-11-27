"""Versioned dataset store with provenance, dedup and leakage guards.

Layout under the data root:
  datasets/<source>/vNNNN.jsonl       source in qwen|dart|human|external|rejected|disputed
  manifests/vNNNN.json
  protected/test_hashes.json
"""
from __future__ import annotations

import hashlib
import json
import re
import time
from datetime import datetime, timezone
from pathlib import Path

SOURCES = ["qwen", "dart", "experience", "human", "external", "rejected", "disputed"]


def utcnow() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def norm(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


def h16(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def canonical(example: dict) -> str:
    """Structural fingerprint: dedup on the problem, not the templated prose."""
    d = example.get("domain")
    p = example.get("problem") or {}
    if d == "arithmetic_chain":
        return "arith|%s|" % p.get("start") + "|".join(f"{o}{v}" for o, v in p.get("ops", []))
    if d == "blocks_world":
        return "blocks|%s|%s" % (p.get("initial"), p.get("goal"))
    return "text|" + norm(example.get("question", ""))


def shingles(text: str, k: int = 3):
    toks = norm(text).split()
    return {" ".join(toks[i:i + k]) for i in range(max(0, len(toks) - k + 1))}


def jaccard(a: set, b: set) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


class DatasetStore:
    def __init__(self, root: str, dedup_threshold: float = 0.9):
        self.root = Path(root)
        self.threshold = dedup_threshold
        self.datasets = self.root / "datasets"
        self.manifests = self.root / "manifests"
        self.protected_path = self.root / "protected" / "test_hashes.json"
        for s in SOURCES:
            (self.datasets / s).mkdir(parents=True, exist_ok=True)
        self.manifests.mkdir(parents=True, exist_ok=True)
        self._index: list[tuple[str, set]] = []   # (norm_hash, shingles)
        self._leak: set[str] = set()
        self._load_index()

    # -- versioning ----------------------------------------------------------
    def _next_version(self) -> int:
        files = list(self.manifests.glob("v*.json"))
        return 1 + max((int(f.stem[1:]) for f in files), default=0)

    def current_version(self) -> int:
        return max(0, self._next_version() - 1)

    # -- protected set -------------------------------------------------------
    def set_protected(self, questions: list[str]) -> int:
        self.protected_path.parent.mkdir(parents=True, exist_ok=True)
        hashes = sorted({h16(norm(q)) for q in questions})
        self.protected_path.write_text(json.dumps(hashes, indent=2))
        self._leak = set(hashes)
        return len(hashes)

    def _load_protected(self):
        if self.protected_path.exists():
            self._leak = set(json.loads(self.protected_path.read_text()))

    # -- dedup index ---------------------------------------------------------
    def _load_index(self):
        self._index = []
        for src in ("qwen", "dart", "experience", "human", "external"):
            for f in sorted((self.datasets / src).glob("v*.jsonl")):
                for line in f.read_text().splitlines():
                    try:
                        ex = json.loads(line)
                        self._index.append((ex["norm_hash"], set(ex["shingles"])))
                    except Exception:
                        pass
        self._load_protected()

    def similarity(self, text: str) -> float:
        sh = shingles(text)
        return max((jaccard(sh, s) for _, s in self._index), default=0.0)

    # -- classification ------------------------------------------------------
    def classify(self, example: dict) -> tuple[str, str | None]:
        """Return (bucket, reason). bucket in accepted sources or rejected/disputed."""
        canon = canonical(example)
        for h in (h16(norm(example.get("question", ""))), h16(canon)):
            if h in self._leak:
                return "rejected", "leakage: matches protected test set"
        sim = self.similarity_from_hash(h16(canon))
        if sim >= self.threshold:
            return "rejected", f"duplicate: similarity {sim:.2f} >= {self.threshold}"
        v = example.get("verification") or {}
        if v.get("passed") is None:
            return "disputed", "quarantined: no automatic verifier"
        if v.get("passed") is False:
            return "disputed", "failed verification"
        return example["source"], None

    def similarity_from_hash(self, canon_hash: str) -> float:
        for h, sh in self._index:
            if h == canon_hash:
                return 1.0
        return 0.0

    # -- write ---------------------------------------------------------------
    def add(self, example: dict) -> dict:
        example.setdefault("created_at", utcnow())
        canon = canonical(example)
        example["canonical"] = canon
        example["norm_hash"] = h16(canon)
        example["shingles"] = sorted(shingles(canon))
        bucket, reason = self.classify(example)
        example["bucket"] = bucket
        example["bucket_reason"] = reason
        version = self._next_version()
        path = self.datasets / bucket / f"v{version:04d}.jsonl"
        with open(path, "a") as f:
            f.write(json.dumps(example) + "\n")
        self._index.append((example["norm_hash"], set(example["shingles"])))
        return example

    # -- stats / manifest ----------------------------------------------------
    def stats(self) -> dict:
        out = {"version": self.current_version(), "protected": len(self._leak), "buckets": {}}
        for src in SOURCES:
            rows = []
            for f in sorted((self.datasets / src).glob("v*.jsonl")):
                rows += [json.loads(l) for l in f.read_text().splitlines() if l.strip()]
            by_domain, by_diff, by_method = {}, {}, {}
            for r in rows:
                by_domain[r.get("domain")] = by_domain.get(r.get("domain"), 0) + 1
                by_diff[r.get("difficulty")] = by_diff.get(r.get("difficulty"), 0) + 1
                m = (r.get("verification") or {}).get("method")
                by_method[m] = by_method.get(m, 0) + 1
            out["buckets"][src] = {"count": len(rows), "by_domain": by_domain,
                                   "by_difficulty": by_diff, "by_verification": by_method}
        return out

    def write_manifest(self, config: dict) -> dict:
        version = self._next_version()
        m = {"version": version, "created_at": utcnow(), "config": config,
             "stats": self.stats(), "files": {}}
        for src in SOURCES:
            for f in sorted((self.datasets / src).glob("v*.jsonl")):
                m["files"][str(f.relative_to(self.root))] = h16(f.read_text())
        (self.manifests / f"v{version:04d}.json").write_text(json.dumps(m, indent=2))
        return m

    def accepted_examples(self, sources=("qwen", "dart", "experience", "human", "external")) -> list[dict]:
        out = []
        for src in sources:
            for f in sorted((self.datasets / src).glob("v*.jsonl")):
                out += [json.loads(l) for l in f.read_text().splitlines() if l.strip()]
        return out