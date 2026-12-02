"""Test C annotation support: a frozen, department-stratified sample of real GTÜ announcements and
per-annotator label files (two annotators -> Cohen's kappa, see evaluation/agreement.py).

    data/splits/test_c_ids.json     frozen sample (created once, never re-drawn)
    data/labels/<annotator>.jsonl   one line per decision; the latest line for an id wins
"""
from __future__ import annotations

import json
import random
import re
from collections import defaultdict
from datetime import datetime
from pathlib import Path

from .classification import CATEGORIES
from .pipeline import read_jsonl
from .textutils import fold

LABELS = CATEGORIES + ["other"]  # "other": none of the six classes (course schedules, elections, theses ...)
SAMPLE_SIZE, SAMPLE_SEED = 150, 2026


def gtu_records(data_dir: Path) -> list[dict]:
    return [r for p in sorted((data_dir / "gtu").glob("*.jsonl")) for r in read_jsonl(p)]


def test_c_ids(data_dir: Path, records: list[dict]) -> list[str]:
    """Frozen sample: round-robin over departments (seeded shuffle), skipping link-only items."""
    path = data_dir / "splits" / "test_c_ids.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))["ids"]
    by_dept = defaultdict(list)
    for r in records:
        if r.get("kind") != "link":
            by_dept[r.get("department") or "?"].append(r["id"])
    rng = random.Random(SAMPLE_SEED)
    pools = []
    for d in sorted(by_dept):
        ids = sorted(by_dept[d])
        rng.shuffle(ids)
        pools.append(ids)
    ids = []
    while len(ids) < SAMPLE_SIZE and any(pools):
        for pool in pools:
            if pool and len(ids) < SAMPLE_SIZE:
                ids.append(pool.pop())
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"seed": SAMPLE_SEED, "size": len(ids), "created": datetime.now().isoformat(
        timespec="seconds"), "ids": ids}, ensure_ascii=False, indent=1), encoding="utf-8")
    return ids


def annotator_slug(name: str) -> str:
    s = re.sub(r"[^a-z0-9]+", "-", fold(name or "")).strip("-")
    return s[:40] or "anonymous"


def load_labels(data_dir: Path, annotator: str) -> dict[str, str]:
    path = data_dir / "labels" / f"{annotator_slug(annotator)}.jsonl"
    out = {}
    if path.exists():
        for row in read_jsonl(path):
            out[row["id"]] = row["label"]
    return out


def save_label(data_dir: Path, annotator: str, rec_id: str, label: str) -> None:
    if label not in LABELS:
        raise ValueError(f"unknown label {label!r}")
    path = data_dir / "labels" / f"{annotator_slug(annotator)}.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as fh:
        fh.write(json.dumps({"id": rec_id, "label": label, "annotator": annotator,
                             "time": datetime.now().isoformat(timespec="seconds")}, ensure_ascii=False) + "\n")
