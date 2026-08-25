# -*- coding: utf-8 -*-
"""Assert that the Pitzer baseline was scored on the network's test rows.

The three numbers in the earlier version of this benchmark (141 / 356 / 303)
came from ``data/cleaned/none/``, i.e. the pre-cleaning tables, while the
network was scored on the cleaned frozen test set (112 / 353 / 254). Two
methods graded on different rows cannot go in one table, and nothing in either
output said so.

This script closes that hole by construction: it recomputes the frozen test set
from the shipped cleaned masters, checks it against ``data/ablation/<system>/``
row for row, and prints a row-id digest that the network side can assert the
same way. Run it before believing any comparison table.

    python check_test_set_identity.py --repo-root <v13 root> \
        --results results/main
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd

JOBS = [("KCl_NaCl_H2O", 50.0), ("KCl_MgCl2_H2O", 100.0),
        ("MgCl2_MgSO4_H2O", 50.0), ("MgCl2_MgSO4_H2O", 100.0)]


def digest(ids) -> str:
    return hashlib.sha256(",".join(sorted(map(str, ids))).encode()).hexdigest()


def main(repo: Path, results: Path):
    rows, bad = [], 0
    for sid, split in JOBS:
        raw = pd.read_csv(repo / "data/cleaned/none" / sid / "cleaned_master_dataset.csv")
        cl = pd.read_csv(repo / "data/cleaned/robust_tv" / sid / "cleaned_master_dataset.csv")
        train = raw[raw.temperature_C <= split]
        test = cl[(cl.cleaning_status == "kept") & (cl.temperature_C > split)]
        abl = repo / "data/ablation" / sid / "untouched_nontraining_records.csv"
        shipped, same = None, None
        if abl.exists():
            b = pd.read_csv(abl)
            shipped = len(b)
            same = set(b.row_id) == set(test.row_id)
        d = digest(test.row_id)

        used = None
        for f in sorted(results.glob(f"{sid}__*split{int(split)}__run_record.json")):
            rec = json.loads(f.read_text(encoding="utf-8"))
            used = rec["dataset"]["test_sha256"]
            if used != d:
                bad += 1
                print(f"MISMATCH  {f.name}: record says {used[:12]}, "
                      f"recomputed {d[:12]}")
        rows.append({"system": sid, "split_C": split, "n_train": len(train),
                     "n_test": len(test), "shipped_ablation_n_test": shipped,
                     "identical_to_shipped_ablation_dir": same,
                     "test_rowid_sha256": d,
                     "used_by_pitzer_runs": used is not None})
    df = pd.DataFrame(rows)
    df.to_csv(results / "test_set_identity.csv", index=False)
    print(df.to_string(index=False))
    print()
    if bad:
        print(f"{bad} run record(s) disagree with the recomputed test set.")
        return 1
    print("Every Pitzer run in this directory was scored on the recomputed "
          "frozen test set.")
    print("Assert the same digest on the network side before building any "
          "comparison table.")
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo-root", type=Path, required=True)
    ap.add_argument("--results", type=Path, required=True)
    a = ap.parse_args()
    raise SystemExit(main(a.repo_root, a.results))
