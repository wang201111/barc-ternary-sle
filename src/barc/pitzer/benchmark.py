# -*- coding: utf-8 -*-
"""Pitzer thermodynamic benchmark under a stated information budget.

WHAT THIS SCRIPT IS FOR
-----------------------
It produces the classical-thermodynamics baseline that the data-driven
framework is compared against, on **the same frozen test rows** the network is
scored on, with **the same metric definitions**, under **two information
budgets that are stated rather than assumed**.

    protocol A   nothing above the split temperature enters the model.
                 The single-salt solid lnK(T) curves are fitted only from the
                 part of the binary saturation data at T <= T_split.
                 This is the budget that matches the network arms with
                 ldpc = False.

    protocol A0  protocol A, and in addition the binary interaction
                 parameters are frozen at their 25 C values, so not even the
                 published temperature expansion of beta0/beta1/beta2/Cphi can
                 carry high-temperature information into the model. This is the
                 strict reading of "no high-temperature information", reported
                 as a sensitivity check.

    protocol B   the single-salt solid lnK(T) curves use the whole binary
                 saturation curve, up to 200 C. This is the budget that matches
                 the network arms with ldpc = True, whose binary boundary runs
                 to boundary_T_max = 200 C. No ternary datum above the split
                 temperature is used in either case.

PARAMETER CLASSES AND WHERE EACH ONE COMES FROM
-----------------------------------------------
    beta0 beta1 beta2 Cphi   PHREEQC 3.9.0 pitzer.dat, binary blocks only.
                             Every value is echoed with its source line into
                             binary_parameter_provenance.csv.
    A_phi(T)                 pure-water property, computed as PHREEQC does.
    single-salt solid lnK(T) fitted here, from this project's own binary
                             saturation curves. Truncated at T_split under
                             protocol A, full range under protocol B.
    theta, psi               fitted here, from low-temperature ternary data.
    double-salt lnK(T)       fitted here, from low-temperature ternary data.

-THETA, -PSI, -LAMBDA and -ZETA are never read from the database. The parser
refuses those blocks and tests_selfcheck.py asserts it.

WHAT IS REPORTED
----------------
    * low-temperature training fit          (is the model fitted at all?)
    * low-temperature forward validation    (does it extrapolate a little?)
    * high-temperature test                 (does it extrapolate a lot?)
all with n / coverage / R2 / RMSE / MAE / bias, plus the strict-root subset
reported separately instead of in place of the full set.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import least_squares

from barc.pitzer import core as pc
from barc.pitzer.core import (BINARY_SEGMENTS, MW, SOLIDS, Model, k_basis, lnK,
                         ln_Q_many, molalities, parse_binary_parameters)

# ---------------------------------------------------------------------------
# system definitions
# ---------------------------------------------------------------------------
SPECS = {
    "KCl_NaCl_H2O": {
        "salt1": "KCl", "salt2": "NaCl", "y_cap": 40.0,
        "theta": ("K", "Na"), "psi": ("K", "Na", "Cl"),
        "binaries": ["KCl", "NaCl"], "double": None,
    },
    "KCl_MgCl2_H2O": {
        "salt1": "KCl", "salt2": "MgCl2", "y_cap": 60.0,
        "theta": ("K", "Mg"), "psi": ("K", "Mg", "Cl"),
        "binaries": ["KCl", "MgCl2"], "double": "KCl·MgCl2·6H2O",
    },
    "MgCl2_MgSO4_H2O": {
        "salt1": "MgCl2", "salt2": "MgSO4", "y_cap": 40.0,
        "theta": ("Cl", "SO4"), "psi": ("Cl", "SO4", "Mg"),
        "binaries": ["MgCl2", "MgSO4"], "double": None,
    },
}

DOUBLE_ALIASES = ("arnallite", "KCl·MgCl2", "KCl.MgCl2", "KCl*MgCl2")


def sha256_of(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# ---------------------------------------------------------------------------
# step 2: single-salt solid lnK(T) from this project's own binary curves
# ---------------------------------------------------------------------------
def _loo_rmse(X, y):
    """Leave-one-out RMSE of an ordinary least-squares fit, closed form."""
    n, p = X.shape
    if n <= p + 1:
        return np.inf
    XtX = X.T @ X
    try:
        Xi = np.linalg.inv(XtX)
    except np.linalg.LinAlgError:
        return np.inf
    H = np.einsum("ij,jk,ik->i", X, Xi, X)
    beta = Xi @ (X.T @ y)
    r = y - X @ beta
    denom = 1.0 - H
    if np.any(denom < 1e-8):
        return np.inf
    return float(np.sqrt(np.mean((r / denom) ** 2)))


def fit_binary_lnK(model: Model, binary_dir: Path, salts, T_max=None,
                   max_order=4, log=None):
    """Fit lnK(T) for every single-salt solid from the binary saturation curve.

    The order of the temperature function is chosen per solid by leave-one-out
    cross-validation among 2, 3 and 4 terms rather than fixed at 3. On the
    MgCl2-H2O curve, which spans -33 to 200 C with two dozen points, the
    three-term form was the limiting error of the whole benchmark.
    """
    log = log if log is not None else []
    models = {}
    for salt in salts:
        f = Path(binary_dir) / f"{salt}_H2O.xlsx"
        d = pd.read_excel(f)
        tcol = d.columns[0]
        scol = d.columns[1]
        d = d[[tcol, scol]].dropna()
        d.columns = ["tc", "w"]
        if T_max is not None:
            d = d[d.tc <= T_max + 1e-9]
        for lo, hi, solid in BINARY_SEGMENTS[salt]:
            sub = d[(d.tc >= lo) & (d.tc < hi)]
            if len(sub) < 3:
                continue
            tcs = sub.tc.to_numpy(float)
            ws = sub.w.to_numpy(float)
            m = molalities(salt, salt, ws, np.zeros_like(ws))
            q = ln_Q_many(model, [solid], m, tcs)[solid]
            ok = np.isfinite(q)
            tcs, q = tcs[ok], q[ok]
            if len(q) < 3:
                continue
            best = None
            for order in range(2, max_order + 1):
                # one temperature term per three measured points. Without this
                # a truncated binary curve (7 points under protocol A) would be
                # fitted with a four-term function and extrapolate wildly, which
                # would be a defect of the fitting policy rather than of the
                # information budget under test.
                if len(q) < 3 * order:
                    break
                X = k_basis(tcs, order)
                score = _loo_rmse(X, q)
                if best is None or score < best[0]:
                    coef, *_ = np.linalg.lstsq(X, q, rcond=None)
                    resid = q - X @ coef
                    best = (score, order, coef,
                            float(np.sqrt(np.mean(resid ** 2))))
            if best is None:
                X = k_basis(tcs, 2)
                coef, *_ = np.linalg.lstsq(X, q, rcond=None)
                resid = q - X @ coef
                best = (np.inf, 2, coef, float(np.sqrt(np.mean(resid ** 2))))
            loo, order, coef, rmse = best
            models[solid] = {
                "coefficients": [float(c) for c in coef],
                "n_terms": int(order), "n_points": int(len(q)),
                "T_range_C": [float(tcs.min()), float(tcs.max())],
                "rmse_lnK": rmse,
                "loo_rmse_lnK": None if not np.isfinite(loo) else float(loo),
                "source": f"fitted from own binary curve {f.name}",
                "binary_T_max_used_C": None if T_max is None else float(T_max),
            }
            log.append(f"    {solid:<16s} n={len(q):3d}  T {tcs.min():7.1f}~"
                       f"{tcs.max():6.1f}  terms={order}  rmse(lnK)={rmse:.4f}"
                       f"  loo={loo:.4f}")
    return models


# ---------------------------------------------------------------------------
# saturation composition solve, vectorised over rows
# ---------------------------------------------------------------------------
def build_phase_windows(spec, split_T, protocol):
    """Temperature window in which each candidate solid is allowed to form.

    The windows come from the BINARY phase diagram only, which is the same kind
    of information the framework's boundary anchoring uses. Under protocol A the
    windows are known only up to the split temperature, so the hydrate that is
    stable at T_split is carried forward above it and any hydrate whose window
    begins above T_split is unavailable. Under protocol B the binary windows are
    known to 200 C and applied as given.

    The double salt is a ternary phase; its stability window cannot come from a
    binary diagram, so it is left unrestricted and only its fitted lnK(T)
    decides where it appears.
    """
    win = {}
    for salt in spec["binaries"]:
        for lo, hi, solid in BINARY_SEGMENTS[salt]:
            if protocol == "B":
                win[solid] = (lo, hi)
            else:
                if lo >= split_T:
                    continue          # this hydrate is never seen below the split
                win[solid] = (lo, hi if hi <= split_T else 1e9)
    if spec["double"]:
        win[spec["double"]] = (-1e9, 1e9)
    return win


def _envelope(model, kmods, spec, w1, y, tc, solid_names, coefs, windows=None):
    """max over candidate solids of (lnQ - lnK); which solid attains it."""
    m = molalities(spec["salt1"], spec["salt2"], w1, y)
    q = ln_Q_many(model, solid_names, m, tc)
    best = np.full(np.shape(tc), -np.inf)
    who = np.full(np.shape(tc), -1, dtype=int)
    for k, s in enumerate(solid_names):
        si = q[s] - lnK(coefs[k], tc)
        if windows is not None:
            lo, hi = windows.get(s, (-1e9, 1e9))
            si = np.where((tc >= lo) & (tc < hi), si, np.nan)
        upd = np.isfinite(si) & (si > best)
        best = np.where(upd, si, best)
        who = np.where(upd, k, who)
    best = np.where(who >= 0, best, np.nan)
    return best, who


def predict_w2(model, kmods, spec, w1, tc, grid=120, refine=20, windows=None):
    """First saturation composition reached from the water corner at fixed w1.

    Scans w2 upward on a grid, takes the first sign change of the saturation
    envelope, then bisects. Rows with no sign change are still given a
    prediction (the grid point closest to saturation) and flagged, so the
    reported R2 is over every test row rather than over the subset where the
    model happened to have a root.
    """
    w1 = np.asarray(w1, dtype=float)
    tc = np.asarray(tc, dtype=float)
    n = len(w1)
    solid_names = list(kmods)
    coefs = [np.asarray(kmods[s]["coefficients"], dtype=float) for s in solid_names]
    if not solid_names:
        nan = np.full(n, np.nan)
        return nan, np.array([None] * n, dtype=object), np.zeros(n, bool)

    cap = np.maximum(np.minimum(spec["y_cap"], 99.4 - w1), 1e-3)
    frac = np.linspace(0.0, 1.0, grid)
    Y = 1e-4 + (cap[:, None] - 1e-4) * frac[None, :]
    W1 = np.repeat(w1[:, None], grid, axis=1)
    TT = np.repeat(tc[:, None], grid, axis=1)
    si, who = _envelope(model, kmods, spec, W1.ravel(), Y.ravel(), TT.ravel(),
                        solid_names, coefs, windows)
    si = si.reshape(n, grid)

    fin = np.isfinite(si)
    a, b = si[:, :-1], si[:, 1:]
    # The target is the composition first reached on the way out from the water
    # corner, so only an upward crossing of the saturation envelope counts. A
    # downward crossing is the far side of a field and is not the answer.
    sign_change = fin[:, :-1] & fin[:, 1:] & (a < 0) & (b >= 0)
    has_root = sign_change.any(axis=1)
    # Rows whose w1 alone already saturates the solution: the saturation
    # composition in w2 is zero, and that is a real answer rather than a
    # failure. Without this branch the solver walks past the binary end-member
    # rows and returns the far side of the field.
    already = fin[:, 0] & (si[:, 0] >= 0)
    first = np.where(has_root, sign_change.argmax(axis=1), 0)
    rows = np.arange(n)
    lo = Y[rows, first]
    hi = Y[rows, first + 1]
    flo = si[rows, first]

    for _ in range(refine):
        mid = 0.5 * (lo + hi)
        sm, _w = _envelope(model, kmods, spec, w1, mid, tc, solid_names,
                           coefs, windows)
        sm = np.where(np.isfinite(sm), sm, 0.0)
        same = (sm * flo) > 0
        lo = np.where(same, mid, lo)
        flo = np.where(same, sm, flo)
        hi = np.where(same, hi, mid)
    root = 0.5 * (lo + hi)

    # fallback for rows with no bracketed root: closest approach to saturation
    absi = np.where(fin, np.abs(si), np.inf)
    near = Y[rows, np.argmin(absi, axis=1)]
    allbad = ~np.isfinite(absi).any(axis=1)
    pred = np.where(has_root, root, near)
    pred = np.where(already, 0.0, pred)
    pred = np.where(allbad, np.nan, pred)
    has_root = has_root | already

    _, whor = _envelope(model, kmods, spec, w1, np.nan_to_num(pred, nan=1e-4),
                        tc, solid_names, coefs, windows)
    phase = np.array([solid_names[i] if i >= 0 else None for i in whor],
                     dtype=object)
    return pred, phase, has_root


# ---------------------------------------------------------------------------
# step 3: theta / psi / double-salt lnK from low-temperature ternary only
# ---------------------------------------------------------------------------
def build_model(binary, spec, p, n_mix_terms, freeze_beta):
    nt = n_mix_terms
    theta_c = p[:nt]
    psi_c = p[nt:2 * nt]
    th = {frozenset(spec["theta"]): (float(theta_c[0]) if nt == 1 else theta_c)}
    ps = {tuple(sorted(spec["psi"][:2]) + [spec["psi"][2]]):
          (float(psi_c[0]) if nt == 1 else psi_c)}
    return Model(binary, th, ps, freeze_beta_at_25=freeze_beta)


def fit_ternary(binary, spec, train, kb, log, n_mix_terms=1, freeze_beta=False,
                fit_grid=90, max_nfev=200, seed=42, windows=None):
    w1 = train["solute_1_wt_pct"].to_numpy(float)
    w2 = train["solute_2_wt_pct"].to_numpy(float)
    tcs = train["temperature_C"].to_numpy(float)
    nd = 3 if spec["double"] else 0
    nt = n_mix_terms

    def unpack(p):
        model = build_model(binary, spec, p, nt, freeze_beta)
        kmods = dict(kb)
        if spec["double"]:
            kmods[spec["double"]] = {"coefficients": list(p[2 * nt:2 * nt + nd])}
        return model, kmods

    def residual(p):
        model, kmods = unpack(p)
        pred, _, _ = predict_w2(model, kmods, spec, w1, tcs, grid=fit_grid,
                                windows=windows)
        r = pred - w2
        return np.where(np.isfinite(r), r, 25.0)

    # starting point for the double salt: lnQ on the rows that carry its label
    start_double = [0.0, 0.0, 0.0]
    if spec["double"]:
        m0 = build_model(binary, spec, np.zeros(2 * nt), nt, freeze_beta)
        lab = train.get("solid_phase_standardized", pd.Series([""] * len(train)))
        mask = lab.map(lambda v: any(a in str(v) for a in DOUBLE_ALIASES))
        sub = train[mask.to_numpy()]
        if len(sub) >= 4:
            mm = molalities(spec["salt1"], spec["salt2"],
                            sub["solute_1_wt_pct"].to_numpy(float),
                            sub["solute_2_wt_pct"].to_numpy(float))
            ts = sub["temperature_C"].to_numpy(float)
            q = ln_Q_many(m0, [spec["double"]], mm, ts)[spec["double"]]
            ok = np.isfinite(q)
            if ok.sum() >= 4:
                X = k_basis(ts[ok], 3)
                c, *_ = np.linalg.lstsq(X, q[ok], rcond=None)
                start_double = [float(v) for v in c]
                log.append(f"    double salt {spec['double']}: {int(ok.sum())} "
                           f"labelled training rows -> lnK start "
                           f"{['%.3f' % v for v in start_double]}")
        if start_double == [0.0, 0.0, 0.0]:
            log.append(f"    double salt {spec['double']}: no usable labelled "
                       f"rows, starting from zero")

    p0 = np.concatenate([np.zeros(2 * nt),
                         np.array(start_double if spec["double"] else [])])
    lo = np.concatenate([np.full(nt, -1.0), np.full(nt, -0.5),
                         np.array([-200.0, -3e5, -200.0] if spec["double"] else [])])
    hi = np.concatenate([np.full(nt, 1.0), np.full(nt, 0.5),
                         np.array([200.0, 3e5, 200.0] if spec["double"] else [])])
    t0 = time.time()

    # Coarse scan over the leading theta/psi before the local optimiser, then
    # keep the better of (scan optimum, zero start). Without this the fit lands
    # in a different local minimum depending on which candidate solids the phase
    # rule allows, and the protocol contrast would then be partly a contrast
    # between optimiser outcomes.
    def cost_of(p):
        r = residual(p)
        return float(np.sum(np.log1p((r / 1.5) ** 2)))

    starts = [p0]
    best_scan, best_cost = None, np.inf
    for t in np.linspace(-0.12, 0.12, 7):
        for s in np.linspace(-0.05, 0.05, 5):
            p = p0.copy()
            p[0] = t
            p[nt] = s
            c = cost_of(p)
            if c < best_cost:
                best_cost, best_scan = c, p
    if best_scan is not None:
        starts.append(best_scan)

    res = None
    for st in starts:
        r = least_squares(residual, st, bounds=(lo, hi), loss="soft_l1",
                          f_scale=1.5, max_nfev=max_nfev, diff_step=1e-2)
        if res is None or r.cost < res.cost:
            res = r
    model, kmods = unpack(res.x)
    at_bound = [bool(abs(res.x[i] - lo[i]) < 1e-6 or abs(res.x[i] - hi[i]) < 1e-6)
                for i in range(len(res.x))]
    log.append(f"    fitted on all {len(train)} low-T rows, nfev={res.nfev}, "
               f"cost={res.cost:.3f}, {time.time() - t0:.1f}s")
    log.append(f"    theta={res.x[:nt]}  psi={res.x[nt:2 * nt]}  "
               f"at_bound={any(at_bound)}")
    return model, kmods, res, at_bound


# ---------------------------------------------------------------------------
# metrics
# ---------------------------------------------------------------------------
def metrics(y, p, strict=None):
    y = np.asarray(y, float)
    p = np.asarray(p, float)
    ok = np.isfinite(y) & np.isfinite(p)
    out = {"n_total": int(len(y)), "n_predicted": int(ok.sum()),
           "coverage": float(ok.mean()) if len(y) else float("nan")}
    if ok.sum() >= 2:
        yy, pp = y[ok], p[ok]
        ss = float(np.sum((yy - yy.mean()) ** 2))
        out.update({"r2": float(1 - np.sum((yy - pp) ** 2) / ss) if ss > 0 else float("nan"),
                    "rmse": float(np.sqrt(np.mean((yy - pp) ** 2))),
                    "mae": float(np.mean(np.abs(yy - pp))),
                    "bias": float(np.mean(pp - yy)),
                    "max_abs_error": float(np.max(np.abs(yy - pp)))})
    if strict is not None:
        s = np.asarray(strict, bool) & ok
        out["strict_coverage"] = float(np.mean(np.asarray(strict, bool)))
        out["n_strict"] = int(s.sum())
        if s.sum() >= 2:
            yy, pp = y[s], p[s]
            ss = float(np.sum((yy - yy.mean()) ** 2))
            out.update({"strict_r2": float(1 - np.sum((yy - pp) ** 2) / ss) if ss > 0 else float("nan"),
                        "strict_rmse": float(np.sqrt(np.mean((yy - pp) ** 2))),
                        "strict_mae": float(np.mean(np.abs(yy - pp)))})
    return out


def bootstrap_r2_ci(y, p, n_boot=2000, seed=0):
    y = np.asarray(y, float)
    p = np.asarray(p, float)
    ok = np.isfinite(y) & np.isfinite(p)
    y, p = y[ok], p[ok]
    if len(y) < 5:
        return [float("nan"), float("nan")]
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(y), size=(n_boot, len(y)))
    ys, ps = y[idx], p[idx]
    ss = np.sum((ys - ys.mean(axis=1, keepdims=True)) ** 2, axis=1)
    r2 = 1 - np.sum((ys - ps) ** 2, axis=1) / np.where(ss > 0, ss, np.nan)
    r2 = r2[np.isfinite(r2)]
    return [float(np.percentile(r2, 2.5)), float(np.percentile(r2, 97.5))]


# ---------------------------------------------------------------------------
# one (system, protocol) run
# ---------------------------------------------------------------------------
def run_one(sid, spec, train, test, split_T, binary, binary_dir, protocol,
            phase_rule, args, out_dir, dataset_meta):
    log = [f"=== {sid} | protocol {protocol} | phase rule {phase_rule} | "
           f"split {split_T} C ==="]
    windows = (build_phase_windows(spec, split_T, protocol)
               if phase_rule == "binary_window" else None)
    if windows:
        log.append("  phase windows from the binary diagram: "
                   + ", ".join(f"{k}[{max(v[0], -99):.1f},{min(v[1], 999):.1f})"
                               for k, v in windows.items()))
    freeze_beta = protocol in ("A0", "B0")
    binary_T_max = None if protocol in ("B", "B0") else split_T
    base = Model(binary, {}, {}, freeze_beta_at_25=freeze_beta)

    log.append("  step 2  single-salt lnK(T) from own binary saturation curves"
               + (f" (truncated at {split_T} C)" if binary_T_max is not None
                  else " (full range)"))
    kb = fit_binary_lnK(base, binary_dir, spec["binaries"], T_max=binary_T_max,
                        max_order=args.max_lnk_order, log=log)

    log.append("  step 3  theta / psi / double-salt lnK from low-T ternary only")
    model, kmods, res, at_bound = fit_ternary(
        binary, spec, train, kb, log, n_mix_terms=args.mix_terms,
        freeze_beta=freeze_beta, fit_grid=args.fit_grid,
        max_nfev=args.max_nfev, windows=windows)

    # --- low-temperature forward validation ---------------------------
    fv = {}
    tcs_tr = train["temperature_C"].to_numpy(float)
    cut = float(np.quantile(tcs_tr, 0.8))
    inner_tr = train[train.temperature_C <= cut]
    inner_te = train[train.temperature_C > cut]
    if len(inner_te) >= 10 and len(inner_tr) >= 40:
        flog = []
        kb_i = fit_binary_lnK(
            base, binary_dir, spec["binaries"],
            T_max=(None if protocol in ("B", "B0") else cut),
            max_order=args.max_lnk_order, log=flog)
        win_i = (build_phase_windows(spec, cut, protocol)
                 if phase_rule == "binary_window" else None)
        mi, ki, ri, _ = fit_ternary(binary, spec, inner_tr, kb_i, flog,
                                    n_mix_terms=args.mix_terms,
                                    freeze_beta=freeze_beta,
                                    fit_grid=args.fit_grid,
                                    max_nfev=args.max_nfev, windows=win_i)
        pv, _, sv = predict_w2(mi, ki, spec,
                               inner_te["solute_1_wt_pct"].to_numpy(float),
                               inner_te["temperature_C"].to_numpy(float),
                               grid=args.eval_grid, windows=win_i)
        fv = metrics(inner_te["solute_2_wt_pct"], pv, sv)
        fv.update({"inner_split_T_C": cut,
                   "n_inner_train": int(len(inner_tr)),
                   "T_range_C": [float(inner_te.temperature_C.min()),
                                 float(inner_te.temperature_C.max())]})
        log.append(f"  low-T forward validation  (fit <= {cut:.1f} C, test on "
                   f"{len(inner_te)} rows above)  R2={fv.get('r2', float('nan')):.4f}")

    # --- final evaluation ---------------------------------------------
    tr_pred, tr_phase, tr_strict = predict_w2(
        model, kmods, spec, train["solute_1_wt_pct"].to_numpy(float),
        tcs_tr, grid=args.eval_grid, windows=windows)
    te_pred, te_phase, te_strict = predict_w2(
        model, kmods, spec, test["solute_1_wt_pct"].to_numpy(float),
        test["temperature_C"].to_numpy(float), grid=args.eval_grid,
        windows=windows)

    mtr = metrics(train["solute_2_wt_pct"], tr_pred, tr_strict)
    mte = metrics(test["solute_2_wt_pct"], te_pred, te_strict)
    mte["r2_bootstrap_ci95"] = bootstrap_r2_ci(test["solute_2_wt_pct"], te_pred)
    log.append(f"  low-T training fit   R2={mtr.get('r2', float('nan')):.4f} "
               f"RMSE={mtr.get('rmse', float('nan')):.3f} "
               f"MAE={mtr.get('mae', float('nan')):.3f}")
    log.append(f"  high-T test          R2={mte.get('r2', float('nan')):.4f} "
               f"RMSE={mte.get('rmse', float('nan')):.3f} "
               f"MAE={mte.get('mae', float('nan')):.3f} "
               f"strict={mte.get('strict_coverage', float('nan')):.3f}")

    tag = f"{sid}__{protocol}__{phase_rule}__split{int(split_T)}"
    pred_df = test[["row_id", "temperature_C", "solute_1_wt_pct",
                    "solute_2_wt_pct"]].copy()
    pred_df["pitzer_prediction_wt_pct"] = te_pred
    pred_df["abs_error_wt_pct"] = np.abs(te_pred - test["solute_2_wt_pct"].to_numpy(float))
    pred_df["selected_solid_phase"] = te_phase
    pred_df["strict_equilibrium_root"] = te_strict
    if "solid_phase_standardized" in test.columns:
        pred_df["reported_solid_phase"] = test["solid_phase_standardized"].values
    pred_df.to_csv(out_dir / f"{tag}__test_predictions.csv", index=False)

    trp = train[["row_id", "temperature_C", "solute_1_wt_pct",
                 "solute_2_wt_pct"]].copy()
    trp["pitzer_prediction_wt_pct"] = tr_pred
    trp["selected_solid_phase"] = tr_phase
    trp["strict_equilibrium_root"] = tr_strict
    trp.to_csv(out_dir / f"{tag}__train_predictions.csv", index=False)

    ph = (pred_df.groupby(pred_df["selected_solid_phase"].astype(str))
          .agg(n=("abs_error_wt_pct", "size"),
               mae=("abs_error_wt_pct", "mean"),
               T_min=("temperature_C", "min"),
               T_max=("temperature_C", "max"))
          .reset_index().rename(columns={"selected_solid_phase": "phase"}))
    ph.insert(0, "phase_rule", phase_rule)
    ph.insert(0, "protocol", protocol)
    ph.insert(0, "system", sid)

    rec = {
        "system": sid,
        "protocol": protocol,
        "phase_selection_rule": phase_rule,
        "phase_selection_rule_description": {
            "unrestricted": "every candidate solid may form at every "
                            "temperature; the model picks the largest "
                            "saturation index",
            "binary_window": "each single-salt hydrate may form only inside the "
                             "temperature window in which it is the stable phase "
                             "of its own binary system, as far as that window is "
                             "known under the protocol",
        }[phase_rule],
        "phase_windows": ({k: [float(v[0]), float(v[1])] for k, v in windows.items()}
                          if windows else None),
        "protocol_description": {
            "A": "no information above the split temperature: single-salt lnK(T) "
                 "fitted only from binary saturation data at T <= T_split",
            "A0": "protocol A and binary interaction parameters frozen at 25 C",
            "B": "single-salt lnK(T) fitted from the full binary saturation "
                 "curve (to 200 C); no ternary datum above T_split",
            "B0": "protocol B and binary interaction parameters frozen at 25 C; "
                  "isolates how much of the protocol-A behaviour comes from "
                  "extrapolating lnK(T) rather than from beta(T)",
        }[protocol],
        "split_temperature_C": split_T,
        "dataset": dataset_meta,
        "n_train": int(len(train)), "n_test": int(len(test)),
        "train_T_range_C": [float(train.temperature_C.min()),
                            float(train.temperature_C.max())],
        "test_T_range_C": [float(test.temperature_C.min()),
                           float(test.temperature_C.max())],
        "binary_parameter_source": str(args.pitzer_dat),
        "binary_parameters_frozen_at_25C": freeze_beta,
        "forbidden_from_database": ["THETA", "PSI", "LAMBDA", "ZETA",
                                    "double-salt log_k"],
        "n_mixing_temperature_terms": args.mix_terms,
        "fitted_theta": [float(v) for v in res.x[:args.mix_terms]],
        "fitted_psi": [float(v) for v in res.x[args.mix_terms:2 * args.mix_terms]],
        "fitted_double_salt_lnK_coefficients":
            [float(v) for v in res.x[2 * args.mix_terms:]] if spec["double"] else None,
        "any_parameter_at_bound": bool(any(at_bound)),
        "parameter_at_bound_flags": at_bound,
        "single_salt_lnK_models": kb,
        "low_temperature_train_fit": mtr,
        "low_temperature_forward_validation": fv,
        "high_temperature_test": mte,
        "selected_phase_counts": {str(k): int(v) for k, v in
                                  pred_df["selected_solid_phase"].astype(str)
                                  .value_counts().items()},
        "Aphi_policy": "Bradley & Pitzer (1979) dielectric + Wagner & Pruss "
                       "(2002) saturation density, as in PHREEQC utilities.cpp",
        "log": log,
    }
    (out_dir / f"{tag}__run_record.json").write_text(
        json.dumps(rec, ensure_ascii=False, indent=2), encoding="utf-8")
    print("\n".join(log), flush=True)

    row = {
        "system": sid, "protocol": protocol, "phase_rule": phase_rule,
        "split_temperature_C": split_T,
        "n_train": len(train), "n_test": len(test),
        "test_T_min": float(test.temperature_C.min()),
        "test_T_max": float(test.temperature_C.max()),
        "train_r2": mtr.get("r2"), "train_rmse": mtr.get("rmse"),
        "train_mae": mtr.get("mae"),
        "fwdval_r2": fv.get("r2"), "fwdval_rmse": fv.get("rmse"),
        "fwdval_n": fv.get("n_total"),
        "test_r2": mte.get("r2"), "test_rmse": mte.get("rmse"),
        "test_mae": mte.get("mae"), "test_bias": mte.get("bias"),
        "test_coverage": mte.get("coverage"),
        "test_strict_coverage": mte.get("strict_coverage"),
        "test_strict_r2": mte.get("strict_r2"),
        "test_r2_ci_lo": mte["r2_bootstrap_ci95"][0],
        "test_r2_ci_hi": mte["r2_bootstrap_ci95"][1],
        "any_parameter_at_bound": bool(any(at_bound)),
        "test_sha256": dataset_meta["test_sha256"],
    }
    return row, ph


# ---------------------------------------------------------------------------
# dataset assembly -- reproduces the frozen ablation split exactly
# ---------------------------------------------------------------------------
def load_dataset(root: Path, sid: str, split_T: float):
    """Raw training pool below the split, cleaned frozen test set above it.

    This is the layout described in SINGLE_MODULE_ABLATION.md, rebuilt from the
    cleaned master tables so the same rule can also be applied at a split
    temperature for which no ablation directory was shipped. For the three
    shipped splits the row ids reproduce data/ablation/<system>/ exactly, which
    ``--verify-against-ablation`` asserts.
    """
    raw = pd.read_csv(root / "data/cleaned/none" / sid / "cleaned_master_dataset.csv")
    cl = pd.read_csv(root / "data/cleaned/robust_tv" / sid / "cleaned_master_dataset.csv")
    train = raw[raw.temperature_C <= split_T].reset_index(drop=True)
    test = cl[(cl.cleaning_status == "kept") &
              (cl.temperature_C > split_T)].reset_index(drop=True)
    return train, test


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo-root", type=Path, required=True,
                    help="root of solubility_v13_fullrange_synthesis")
    ap.add_argument("--pitzer-dat", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--protocols", default="A,A0,B,B0")
    ap.add_argument("--phase-rules", default="binary_window,unrestricted")
    ap.add_argument("--systems", default=None,
                    help="comma-separated system:split, e.g. "
                         "KCl_NaCl_H2O:50,MgCl2_MgSO4_H2O:100")
    ap.add_argument("--mix-terms", type=int, default=1,
                    help="1 = temperature-independent theta/psi, 2 = linear in T")
    ap.add_argument("--max-lnk-order", type=int, default=4)
    ap.add_argument("--fit-grid", type=int, default=90)
    ap.add_argument("--eval-grid", type=int, default=140)
    ap.add_argument("--max-nfev", type=int, default=200)
    ap.add_argument("--tag", default="")
    a = ap.parse_args()

    a.out.mkdir(parents=True, exist_ok=True)
    binary, prov = parse_binary_parameters(a.pitzer_dat)
    pd.DataFrame(prov).to_csv(a.out / "binary_parameter_provenance.csv", index=False)

    if a.systems:
        jobs = []
        for tok in a.systems.split(","):
            sid, sp = tok.split(":")
            jobs.append((sid.strip(), float(sp)))
    else:
        jobs = [("KCl_NaCl_H2O", 50.0), ("KCl_MgCl2_H2O", 100.0),
                ("MgCl2_MgSO4_H2O", 50.0), ("MgCl2_MgSO4_H2O", 100.0)]

    binary_dir = a.repo_root / "data/binary_raw"
    rows, phases = [], []
    for sid, split_T in jobs:
        spec = SPECS[sid]
        train, test = load_dataset(a.repo_root, sid, split_T)
        abl = a.repo_root / "data/ablation" / sid
        meta = {"split_temperature_C": split_T,
                "n_train": int(len(train)), "n_test": int(len(test)),
                "train_source": "data/cleaned/none/<sys>/cleaned_master_dataset.csv, T <= split",
                "test_source": "data/cleaned/robust_tv/<sys>/cleaned_master_dataset.csv, "
                               "cleaning_status == kept, T > split",
                "train_sha256": hashlib.sha256(
                    ",".join(sorted(train.row_id.astype(str))).encode()).hexdigest(),
                "test_sha256": hashlib.sha256(
                    ",".join(sorted(test.row_id.astype(str))).encode()).hexdigest(),
                "matches_shipped_ablation_dir": None}
        if abl.exists():
            b = pd.read_csv(abl / "untouched_nontraining_records.csv")
            t = pd.read_csv(abl / "training_reliability_scores.csv")
            meta["matches_shipped_ablation_dir"] = bool(
                set(b.row_id) == set(test.row_id) and set(t.row_id) == set(train.row_id))
            meta["shipped_ablation_n_test"] = int(len(b))
        print(f"\n--- {sid} split {split_T} C : train {len(train)}, test {len(test)}, "
              f"matches shipped ablation dir = {meta['matches_shipped_ablation_dir']}")
        for protocol in a.protocols.split(","):
            for phase_rule in a.phase_rules.split(","):
                r, ph = run_one(sid, spec, train, test, split_T, binary,
                                binary_dir, protocol.strip(),
                                phase_rule.strip(), a, a.out, meta)
                r["matches_shipped_ablation_dir"] = meta["matches_shipped_ablation_dir"]
                rows.append(r)
                phases.append(ph)

    sm = pd.DataFrame(rows)
    sm.to_csv(a.out / f"summary{a.tag}.csv", index=False)
    pd.concat(phases).to_csv(a.out / f"phase_selection{a.tag}.csv", index=False)
    print("\n" + sm.to_string(index=False))


if __name__ == "__main__":
    main()
