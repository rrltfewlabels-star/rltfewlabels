"""Report of p65 under the two tie-breaking rules for the cross-validated recipe.

The pre-specification of p65 states that ties in validation go to the earlier epoch and then to the
smaller learning rate. The script that was run, p65_attncut_cv.py, breaks the second tie towards the
larger learning rate, which is the rule written in the pre-specification of p59. This script reads the
cells stored by p65 (validation F1 of every recipe and test F1 of every checkpoint), selects the recipe
under both rules and prints both results side by side. Nothing is trained.

Gate, printed first and enforced: the rule that was run, recomputed here from the stored validation
values, must give the stored recipe in every cell, the stored test F1 of that recipe must equal the
stored cross-validated value, and the macro-averages must equal those printed in the original report
out/p65_attncut_cv_<re-ranker>.txt to the printed decimal.

Usage: RR=minilm6|bgem3 python p65b_tiebreak_report.py > out/p65b_tiebreak_<re-ranker>.txt
"""
import json
import os
import re
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
RR = os.environ.get("RR", "minilm6")
SIZES = [10, 30, 100, 300]


def recipes(d):
    """Turn the stored mapping "learning rate/epoch" -> value into {(learning rate, epoch): value}."""
    return {(float(k.split("/")[0]), int(k.split("/")[1])): v for k, v in d.items()}


def executed(val):
    """Recipe chosen by the rule that was run: best validation, earlier epoch, larger learning rate."""
    return max(val, key=lambda x: (round(val[x], 9), -x[1], x[0]))


def written(val):
    """Recipe chosen by the rule written in the plan: best validation, earlier epoch, smaller learning rate."""
    return max(val, key=lambda x: (round(val[x], 9), -x[1], -x[0]))


def macro(table, n, name):
    """Mean over the collections of the mean over the training sets, in percent of the oracle F1."""
    per = table[(n, name)]
    return sum(sum(v) / len(v) for v in per.values()) / len(per)


def main():
    cells = [json.loads(line) for line in open(HERE / "out" / f"p65_attncut_cv_{RR}.jsonl")]
    keys = {(c["collection"], c["n"], c["seed"]) for c in cells}
    table = defaultdict(lambda: defaultdict(list))
    same_recipe = same_value = changed = changed_value = 0
    order = []
    for c in cells:
        val, test = recipes(c["validation"]), recipes(c["test checkpoints"])
        e, w = executed(val), written(val)
        same_recipe += e == (c["chosen lr"], c["chosen epoch"])
        same_value += abs(test[e] - c["attncut, cross-validated"]) < 1e-12
        changed += e != w
        changed_value += abs(test[e] - test[w]) > 1e-12
        if c["collection"] not in order:
            order.append(c["collection"])
        for name, v in (("margin", c["margin"]), ("executed", test[e]), ("written", test[w])):
            table[(c["n"], name)][c["collection"]].append(100 * v / c["oracle"])

    original = (HERE / "out" / f"p65_attncut_cv_{RR}.txt").read_text()
    block = original.split("macro-average over")[1].split("chosen recipes")[0]
    printed = {int(m.group(1)): [float(x) for x in m.group(2).split()] for m in re.finditer(r"^(\d+)\s+(.+)$", block, re.M)}
    same_macro = all(f"{macro(table, n, 'margin'):.1f}" == f"{printed[n][1]:.1f}" and f"{macro(table, n, 'executed'):.1f}" == f"{printed[n][5]:.1f}" for n in SIZES)
    ok = len(cells) == len(keys) == same_recipe == same_value and same_macro
    print(f"gate, re-ranker {RR}: {len(cells)} cells, {len(keys)} distinct; rule that was run gives the stored recipe in {same_recipe} of {len(cells)}; "
          f"stored test F1 of that recipe equals the stored cross-validated value in {same_value} of {len(cells)}; "
          f"macro-averages equal to the original report: {same_macro}; {'PASS' if ok else 'FAIL'}")
    if not ok:
        sys.exit(1)

    print(f"\ncells where the two rules choose a different recipe: {changed} of {len(cells)}; cells where the test F1 differs: {changed_value}")
    print("\npercent of the oracle F1 on the held-out queries, mean of the training sets")
    print(f"{'collection':16s} {'n':>4s} {'margin':>8s} {'attncut, rule run':>18s} {'attncut, rule written':>22s}")
    for col in order:
        for n in SIZES:
            m, e, w = (sum(table[(n, k)][col]) / len(table[(n, k)][col]) for k in ("margin", "executed", "written"))
            print(f"{col:16s} {n:4d} {m:8.2f} {e:18.2f} {w:22.2f}")
    print("\nmacro-average over the collections, and difference to the margin rule")
    print(f"{'n':>4s} {'margin':>8s} {'rule run':>9s} {'rule written':>13s} {'run - margin':>13s} {'written - margin':>17s}")
    for n in SIZES:
        m, e, w = (macro(table, n, k) for k in ("margin", "executed", "written"))
        print(f"{n:4d} {m:8.2f} {e:9.2f} {w:13.2f} {e - m:+13.2f} {w - m:+17.2f}")
    print("\nThese are differences of means over five training sets per collection, without an interval; "
          "a difference of a few hundredths of a point is not evidence for either method.")


if __name__ == "__main__":
    main()
