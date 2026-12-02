"""Inter-annotator agreement on Test C and the adjudicated gold file.

    python evaluation/agreement.py                  # kappa for every pair of annotators in data/labels/
    python evaluation/agreement.py --gold helin nisa   # also write data/gtu_test_c.jsonl from agreed items

Cohen's kappa is computed on the items both annotators labelled. Disagreements are listed so the team can
discuss them; only agreed items go into the gold file (resolve the rest, then re-run).
"""
import argparse
import itertools
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from campus_assistant.labeling import LABELS, gtu_records, load_labels  # noqa: E402


def cohen_kappa(a, b):
    n = len(a)
    if n == 0:
        return float("nan")
    po = sum(x == y for x, y in zip(a, b)) / n
    ca, cb = Counter(a), Counter(b)
    pe = sum(ca[k] * cb[k] for k in LABELS) / (n * n)
    return 1.0 if pe == 1 else (po - pe) / (1 - pe)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gold", nargs=2, metavar=("A", "B"), help="write agreed items of annotators A and B as gold")
    args = ap.parse_args()
    data = ROOT / "data"
    files = sorted((data / "labels").glob("*.jsonl"))
    anns = {f.stem: load_labels(data, f.stem) for f in files}
    if len(anns) < 2:
        print(f"need two annotators in data/labels/, found: {list(anns) or 'none'}")
        return
    for a, b in itertools.combinations(anns, 2):
        common = sorted(set(anns[a]) & set(anns[b]))
        la, lb = [anns[a][i] for i in common], [anns[b][i] for i in common]
        agree = sum(x == y for x, y in zip(la, lb))
        print(f"{a} vs {b}: {len(common)} shared items · raw agreement {agree}/{len(common)} · "
              f"Cohen's kappa = {cohen_kappa(la, lb):.3f}")
        dis = [(i, anns[a][i], anns[b][i]) for i in common if anns[a][i] != anns[b][i]]
        for i, x, y in dis[:20]:
            print(f"   disagree {i}: {a}={x}  {b}={y}")
    if args.gold:
        a, b = args.gold
        recs = {r["id"]: r for r in gtu_records(data)}
        gold = [dict(recs[i], category=anns[a][i]) for i in sorted(set(anns[a]) & set(anns[b]))
                if anns[a][i] == anns[b][i] and i in recs]
        out = data / "gtu_test_c.jsonl"
        out.write_text("".join(json.dumps(g, ensure_ascii=False) + "\n" for g in gold), encoding="utf-8")
        print(f"wrote {len(gold)} agreed items to {out.relative_to(ROOT)} · labels: {dict(Counter(g['category'] for g in gold))}")


if __name__ == "__main__":
    main()
