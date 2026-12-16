"""Spread over the training sets of the difference between Choppy and the margin rule fitted with ten queries.

Reads the stored runs of p59 (one JSON line per collection, number of labeled queries and training set) and
writes out/p80_choppy_crossing_spread.txt.  For each training set the difference is the macro-average over the
collections of the percent of the oracle F1 of Choppy with the cross-validated recipe at n labeled queries,
minus that of the margin rule fitted with ten queries of the same training set.  Nothing is trained.

Usage: python p80_choppy_crossing_spread.py
"""
import collections
import json
from pathlib import Path

OUT = Path(__file__).resolve().parent / "out"
KEY = "choppy-shape, cross-validated"
QUOTED = {"minilm6": 0.73, "bgem3": 0.63}


def differences(rows, n):
    """Difference to the margin rule fitted with ten queries, one value per training set."""
    cell = collections.defaultdict(dict)
    for r in rows:
        cell[(r["collection"], r["seed"])][r["n"]] = r
    names = sorted({c for c, _ in cell})
    seeds = sorted({s for _, s in cell})
    percent = lambda r, key: 100 * r[key] / r["oracle"]
    return [sum(percent(cell[(c, s)][n], KEY) - percent(cell[(c, s)][10], "margin") for c in names) / len(names) for s in seeds]


def main():
    lines = ["Choppy with the cross-validated recipe at n labeled queries minus the margin rule fitted with ten queries,",
             "in points of percent of the oracle F1, macro-average over the five collections, one value per training set.",
             "Retrospective and descriptive (p80_NOTA_2026-12-15.md).", ""]
    for tag in ("minilm6", "bgem3"):
        rows = [json.loads(line) for line in open(OUT / f"p59_choppy_cv_{tag}.jsonl")]
        for n in (30, 100, 300):
            d = differences(rows, n)
            lines.append(f"{tag:8s} n={n:3d}  " + " ".join(f"{x:+.2f}" for x in d) + f"   mean {sum(d) / len(d):+.2f}   range {min(d):+.1f} to {max(d):+.1f}   positive in {sum(x > 0 for x in d)} of {len(d)}")
        mean = sum(differences(rows, 100)) / 5
        lines.append(f"{tag:8s} gate: mean at n=100 is {mean:+.2f}, the article quotes {QUOTED[tag]:+.2f}: {'PASS' if round(mean, 2) == QUOTED[tag] else 'FAIL'}")
        lines.append("")
    (OUT / "p80_choppy_crossing_spread.txt").write_text("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
