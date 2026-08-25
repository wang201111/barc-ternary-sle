# -*- coding: utf-8 -*-
"""Collect every run into the two tables the paper needs.

main_text_table.csv   protocol A (both phase rules) and protocol B, which is
                      what section 2.6 / 3.4 reports.
si_table.csv          protocols A0 and B0, the frozen-beta sensitivity.
phase_selection.csv   which solid the model chose on each test row, pooled.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

MAIN_PROTOCOLS = ["A", "B"]
SI_PROTOCOLS = ["A0", "B0"]

COLS = ["system", "split_temperature_C", "protocol", "phase_rule",
        "n_train", "n_test", "test_T_min", "test_T_max",
        "train_r2", "train_rmse", "train_mae",
        "fwdval_n", "fwdval_r2", "fwdval_rmse",
        "test_r2", "test_r2_ci_lo", "test_r2_ci_hi",
        "test_rmse", "test_mae", "test_bias",
        "test_coverage", "test_strict_coverage", "test_strict_r2",
        "any_parameter_at_bound", "matches_shipped_ablation_dir",
        "test_sha256"]


def main(root: Path):
    sums = sorted(root.glob("summary*.csv"))
    df = pd.concat([pd.read_csv(f) for f in sums], ignore_index=True)
    df = df.drop_duplicates(subset=["system", "split_temperature_C",
                                    "protocol", "phase_rule"], keep="last")
    order = {"KCl_NaCl_H2O": 0, "KCl_MgCl2_H2O": 1, "MgCl2_MgSO4_H2O": 2}
    df["_o"] = df.system.map(order)
    df = df.sort_values(["_o", "split_temperature_C", "protocol",
                         "phase_rule"]).drop(columns="_o")
    df = df[[c for c in COLS if c in df.columns]]
    df.to_csv(root / "summary_all.csv", index=False)
    df[df.protocol.isin(MAIN_PROTOCOLS)].to_csv(root / "main_text_table.csv",
                                                index=False)
    df[df.protocol.isin(SI_PROTOCOLS)].to_csv(root / "si_table.csv", index=False)

    phs = sorted(root.glob("phase_selection*.csv"))
    if phs:
        ph = pd.concat([pd.read_csv(f) for f in phs], ignore_index=True)
        ph = ph.drop_duplicates()
        ph.to_csv(root / "phase_selection_all.csv", index=False)

    show = ["system", "split_temperature_C", "protocol", "phase_rule",
            "n_test", "train_r2", "fwdval_r2", "test_r2", "test_rmse",
            "test_mae", "test_strict_coverage"]
    print(df[[c for c in show if c in df.columns]].to_string(index=False))
    return df


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", type=Path, required=True)
    main(ap.parse_args().results)
