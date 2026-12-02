import json

from campus_assistant import labeling
from evaluation.agreement import cohen_kappa


def _write_gtu(tmp_path, n_per_dept=30, depts=("Fizik", "Kimya", "Matematik")):
    (tmp_path / "gtu").mkdir()
    for d in depts:
        rows = [{"id": f"{d}-{i}", "department": d, "kind": "link" if i == 0 else "page", "title": "t", "text": "x"}
                for i in range(n_per_dept)]
        (tmp_path / "gtu" / f"{d}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def test_sample_is_frozen_balanced_and_skips_links(tmp_path):
    _write_gtu(tmp_path)
    recs = labeling.gtu_records(tmp_path)
    ids = labeling.test_c_ids(tmp_path, recs)
    assert len(ids) == 87  # 3 departments x 29 non-link items < 150
    assert not any(i.endswith("-0") for i in ids)
    assert labeling.test_c_ids(tmp_path, recs[:5]) == ids  # second call reads the frozen file


def test_labels_latest_wins(tmp_path):
    labeling.save_label(tmp_path, "Helin S.", "a", "exam")
    labeling.save_label(tmp_path, "Helin S.", "a", "other")
    assert labeling.load_labels(tmp_path, "helin s") == {"a": "other"}


def test_kappa():
    assert cohen_kappa(["exam", "event", "exam"], ["exam", "event", "exam"]) == 1.0
    assert abs(cohen_kappa(["exam", "exam", "event", "event"], ["exam", "event", "exam", "event"])) < 1e-9
