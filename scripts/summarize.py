"""Aggregate results/*/log.json into a mean +- std table (one row per norm kind and depth).

  python scripts/summarize.py --results results            # validation accuracy (always available)
  python scripts/summarize.py --results results --test     # also test accuracy (runs made with --final_test)
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


def ms(v):
    return f"{np.mean(v) * 100:.2f} ± {np.std(v, ddof=1) * 100:.2f}" if len(v) > 1 else (f"{v[0] * 100:.2f}" if v else "-")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--test", action="store_true")
    a = ap.parse_args()
    rows = defaultdict(lambda: defaultdict(list))
    diverged = defaultdict(int)
    for f in sorted(Path(a.results).glob("*/log.json")):
        l = json.load(open(f))
        key = (l["args"]["norm"], l["args"]["depth"], l["args"]["lr"], l["args"]["alpha0"])
        if l.get("diverged"):
            diverged[key] += 1
            continue
        rows[key]["val"].append(l["final_val_acc"])
        rows[key]["trainloss"].append(l["eval_mode_train_loss"])
        if "test_acc" in l:
            rows[key]["test"].append(l["test_acc"])
        rows[key]["seeds"].append(l["args"]["seed"])
    head = "| norm | depth | lr | alpha0 | seeds | val acc (%) | eval-mode train loss |" + (" test acc (%) |" if a.test else "")
    print(head)
    print("|" + "---|" * (head.count("|") - 1))
    for key, r in sorted(rows.items()):
        n, d, lr, a0 = key
        line = f"| {n} | {d} | {lr:g} | {a0:g} | {len(r['seeds'])} (div: {diverged[key]}) | {ms(r['val'])} | {np.mean(r['trainloss']):.4f} |"
        if a.test:
            line += f" {ms(r['test'])} |"
        print(line)


if __name__ == "__main__":
    main()
