#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Component-exchange test behind the KCl-MgCl2-H2O diagnosis in Section 3.4.

Protocol A and Protocol B differ in two independent components:

1. the single-salt ln K(T) curves fitted in step 2, and
2. the mixing parameters theta, psi and the double-salt ln K(T) fitted jointly
   in step 3.

Crossing the two components between protocols gives four combinations on the
same frozen high-temperature test rows. The purpose is to separate "Protocol B
is worse because theta and psi were not re-optimised well enough" from
"Protocol B is worse even after full re-optimisation".

Inputs are the run records and per-row predictions written by
``experiments/run_pitzer_benchmark.py``; no refitting is performed here.

Example
-------
    python experiments/run_freeze_vs_refit.py \
        --results results/pitzer \
        --system KCl_MgCl2_H2O --split 100
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from barc.pitzer.benchmark import SPECS, predict_w2  # noqa: E402
from barc.pitzer.core import Model  # noqa: E402


def build_binary_dict(provenance_csv: Path) -> dict:
    """Rebuild the binary beta/C parameters from the provenance table.

    The provenance table stores the verbatim ``pitzer.dat`` source line for every
    binary parameter that enters the model, so the parameters can be restored
    without a second pass over the database.
    """
    out: dict = {}
    with provenance_csv.open(encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            cation, anion = row["pair"].split("-")
            tokens = row["source_line"].split("#")[0].split()
            coefficients = [float(v) for v in tokens[2:]]
            coefficients += [0.0] * (6 - len(coefficients))
            out.setdefault((cation, anion), {})[row["parameter"]] = coefficients[:6]
    return out


def load_record(results: Path, system: str, protocol: str, rule: str,
                split: int) -> dict:
    path = results / f"{system}__{protocol}__{rule}__split{split}__run_record.json"
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def load_test_rows(results: Path, system: str, protocol: str, rule: str,
                   split: int):
    path = results / f"{system}__{protocol}__{rule}__split{split}__test_predictions.csv"
    rows = list(csv.DictReader(path.open(encoding="utf-8")))
    ids = [r["row_id"] for r in rows]
    w1 = np.array([float(r["solute_1_wt_pct"]) for r in rows])
    tc = np.array([float(r["temperature_C"]) for r in rows])
    y = np.array([float(r["solute_2_wt_pct"]) for r in rows])
    reported = np.array([float(r["pitzer_prediction_wt_pct"]) for r in rows])
    return ids, w1, tc, y, reported


def r2_score(y: np.ndarray, pred: np.ndarray) -> float:
    return float(1.0 - np.sum((y - pred) ** 2) / np.sum((y - y.mean()) ** 2))


def rmse(y: np.ndarray, pred: np.ndarray) -> float:
    return float(np.sqrt(np.mean((y - pred) ** 2)))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results/pitzer"))
    parser.add_argument("--system", default="KCl_MgCl2_H2O")
    parser.add_argument("--rule", default="binary_window")
    parser.add_argument("--split", type=int, default=100)
    parser.add_argument("--out", type=Path,
                        default=Path("results/pitzer/component_exchange.csv"))
    args = parser.parse_args()

    binary = build_binary_dict(args.results / "binary_parameter_provenance.csv")
    spec = SPECS[args.system]

    records = {p: load_record(args.results, args.system, p, args.rule, args.split)
               for p in ("A", "B")}

    ids, w1, tc, y, pred_a = load_test_rows(
        args.results, args.system, "A", args.rule, args.split)
    ids_b, w1_b, tc_b, y_b, pred_b = load_test_rows(
        args.results, args.system, "B", args.rule, args.split)
    if ids != ids_b or not np.allclose(y, y_b):
        raise RuntimeError("Protocol A and B were scored on different test rows.")

    windows = {k: tuple(v) for k, v in records["A"]["phase_windows"].items()}

    def single_salt(rec: dict) -> dict:
        models = rec["single_salt_lnK_models"]
        return {name: {"coefficients": models[name]["coefficients"]}
                for name in models}

    def ternary(rec: dict):
        model = Model(
            binary=binary,
            theta={frozenset(spec["theta"]): rec["fitted_theta"][0]},
            psi={tuple(sorted(spec["psi"][:2]) + [spec["psi"][2]]):
                 rec["fitted_psi"][0]},
        )
        double = ({spec["double"]:
                   {"coefficients": rec["fitted_double_salt_lnK_coefficients"]}}
                  if spec["double"] else {})
        return model, double

    rows_out = []
    for lnk_from in ("A", "B"):
        for mix_from in ("A", "B"):
            model, double = ternary(records[mix_from])
            kmods = dict(single_salt(records[lnk_from]))
            kmods.update(double)
            pred, _, _ = predict_w2(model, kmods, spec, w1, tc,
                                    grid=140, refine=20, windows=windows)
            rows_out.append({
                "system": args.system,
                "phase_rule": args.rule,
                "split_temperature_C": args.split,
                "single_salt_lnK_from": lnk_from,
                "mixing_terms_from": mix_from,
                "n_test": len(y),
                "test_r2": r2_score(y, pred),
                "test_rmse": rmse(y, pred),
            })
            print(f"  lnK={lnk_from}  theta/psi={mix_from}  "
                  f"R2={rows_out[-1]['test_r2']:.4f}  "
                  f"RMSE={rows_out[-1]['test_rmse']:.3f}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows_out[0]))
        writer.writeheader()
        writer.writerows(rows_out)
    print("written:", args.out)


if __name__ == "__main__":
    main()
