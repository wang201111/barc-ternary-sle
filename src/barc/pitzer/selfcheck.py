# -*- coding: utf-8 -*-
"""Self-checks that must pass before any number in the report is believed.

1. A_phi against published values at 0/25/60/100/150/200 C.
2. Saturation-line water density against steam-table values.
3. The vectorised activity model against the scalar implementation in
   ``run_pitzer_protocolB.py`` (the version whose results are already in the
   thread), at random ternary compositions across the whole temperature range.
4. That the database parser never returns anything from -THETA/-PSI/-LAMBDA/
   -ZETA, which is the assumption the whole information-budget argument rests
   on.
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np

from barc.pitzer import core as pc

HERE = Path(__file__).resolve().parent
FAILURES = []


def check(name, ok, detail=""):
    status = "PASS" if ok else "FAIL"
    print(f"[{status}] {name}  {detail}")
    if not ok:
        FAILURES.append(name)


def load_scalar(path: Path):
    spec = importlib.util.spec_from_file_location("scalar_pitzer", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["scalar_pitzer"] = mod
    spec.loader.exec_module(mod)
    return mod


def main(pitzer_dat: Path, scalar_script: Path | None):
    # --- 1. A_phi ------------------------------------------------------
    # Reference band, not exact literature digits: A_phi values quoted in the
    # Pitzer literature differ in the third decimal between compilations, so
    # the check is that the implementation sits inside that band and, above
    # all, that it *rises* with temperature (the defect the frozen-A_phi
    # version of this benchmark had).
    ref = {0: 0.377, 25: 0.392, 60: 0.418, 100: 0.461,
           150: 0.530, 200: 0.623}
    got = {t: float(pc.aphi(t)) for t in ref}
    worst = max(abs(got[t] - ref[t]) for t in ref)
    check("A_phi inside tabulated band (+-0.005)", worst < 5e-3,
          " ".join(f"{t}C={got[t]:.4f}" for t in sorted(got)))

    # --- 2. water density ---------------------------------------------
    rho_ref = {0: 0.99984, 25: 0.99705, 100: 0.95835, 200: 0.86469}
    rho_got = {t: float(pc.rho_0_sat(t)) for t in rho_ref}
    worst_r = max(abs(rho_got[t] - rho_ref[t]) for t in rho_ref)
    check("rho_water vs steam table", worst_r < 2e-3,
          " ".join(f"{t}C={rho_got[t]:.5f}" for t in sorted(rho_got)))

    # --- 3. parser ------------------------------------------------------
    binary, prov = pc.parse_binary_parameters(pitzer_dat)
    needed = [("K", "Cl"), ("Na", "Cl"), ("Mg", "Cl"), ("Mg", "SO4")]
    check("all four binary pairs parsed",
          all(k in binary for k in needed),
          f"{len(binary)} pairs, {len(prov)} source lines")
    check("Mg-SO4 carries a beta2 term", "B2" in binary[("Mg", "SO4")])
    check("no theta/psi leaked into the model",
          all(set(v).issubset({"B0", "B1", "B2", "C0"}) for v in binary.values()))

    # --- 4. vectorised vs scalar ---------------------------------------
    if scalar_script and scalar_script.exists():
        sc = load_scalar(scalar_script)
        rng = np.random.default_rng(0)
        cases = [("KCl", "NaCl", ("K", "Na"), ("K", "Na", "Cl"), "NaCl·2H2O"),
                 ("KCl", "MgCl2", ("K", "Mg"), ("K", "Mg", "Cl"), "KCl·MgCl2·6H2O"),
                 ("MgCl2", "MgSO4", ("Cl", "SO4"), ("Cl", "SO4", "Mg"), "MgSO4·H2O")]
        worst_all = 0.0
        for s1, s2, th, ps, solid in cases:
            theta = {frozenset(th): float(rng.normal(0, 0.05))}
            psi = {tuple(sorted(ps[:2]) + [ps[2]]): float(rng.normal(0, 0.02))}
            mv = pc.Model(binary, theta, psi)
            ms = sc.Model(binary, theta, psi)
            w1 = rng.uniform(1, 20, 40)
            w2 = rng.uniform(1, 20, 40)
            tcs = rng.uniform(-20, 200, 40)
            mm = pc.molalities(s1, s2, w1, w2)
            qv = pc.ln_Q(mv, solid, mm, tcs)
            qs = np.array([sc.ln_Q(ms, solid, sc.molalities(s1, s2, w1[i], w2[i]),
                                   float(tcs[i])) for i in range(40)])
            d = float(np.nanmax(np.abs(qv - qs)))
            worst_all = max(worst_all, d)
            check(f"vectorised ln_Q == scalar ({s1}-{s2}, {solid})", d < 1e-8,
                  f"max|diff|={d:.2e}")
        check("overall vectorisation agreement", worst_all < 1e-8,
              f"max|diff|={worst_all:.2e}")
    else:
        print("[SKIP] scalar cross-check (reference script not supplied)")

    print()
    if FAILURES:
        print("FAILED:", ", ".join(FAILURES))
        return 1
    print("all self-checks passed")
    return 0


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--pitzer-dat", type=Path, required=True)
    ap.add_argument("--scalar-script", type=Path, default=None)
    a = ap.parse_args()
    sys.exit(main(a.pitzer_dat, a.scalar_script))
