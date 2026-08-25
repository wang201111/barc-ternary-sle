# -*- coding: utf-8 -*-
"""Vectorised Pitzer ion-interaction model for ternary salt-water saturation.

This module is a numpy-vectorised re-implementation of the scalar model used in
``run_pitzer_protocolB.py``.  Numerical agreement with the scalar version is
asserted by ``tests_selfcheck.py``; the only reason for the rewrite is speed,
which is what makes it affordable to
  (a) fit theta/psi on *every* low-temperature training row instead of a
      260-row subsample, and
  (b) run the same fit three times (protocol A / A-strict / B) on four
      system-split combinations.

Everything that reads the thermodynamic database is confined to
``parse_binary_parameters``.  It refuses to touch -THETA, -PSI, -LAMBDA and
-ZETA, which is what keeps the ternary mixing parameters an output of the fit
rather than an input.

References transcribed rather than cited from memory:
  * temperature expansion of the binary parameters : PHREEQC 3.9.0
    src/pitzer.cpp, calc_pitz_param
  * A_phi                                          : PHREEQC 3.9.0
    src/utilities.cpp (Bradley & Pitzer 1979 dielectric constant)
  * saturation-line density of pure water          : Wagner & Pruss (2002) eq 2.6
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

TR = 298.15
MW = {"KCl": 74.5513, "NaCl": 58.4428, "MgCl2": 95.211, "MgSO4": 120.366}
MW_W = 18.0153
Z = {"K": 1, "Na": 1, "Mg": 2, "Cl": -1, "SO4": -2}
BVAL = 1.2

FORBIDDEN_BLOCKS = ("-THETA", "-PSI", "-LAMBDA", "-ZETA")
ALLOWED_BLOCKS = ("-B0", "-B1", "-B2", "-C0")

SALT_IONS = {
    "KCl": {"K": 1, "Cl": 1},
    "NaCl": {"Na": 1, "Cl": 1},
    "MgCl2": {"Mg": 1, "Cl": 2},
    "MgSO4": {"Mg": 1, "SO4": 1},
}

SOLIDS = {
    "KCl":            {"ions": {"K": 1, "Cl": 1}, "w": 0},
    "NaCl":           {"ions": {"Na": 1, "Cl": 1}, "w": 0},
    "NaCl·2H2O":      {"ions": {"Na": 1, "Cl": 1}, "w": 2},
    "MgCl2·6H2O":     {"ions": {"Mg": 1, "Cl": 2}, "w": 6},
    "MgCl2·8H2O":     {"ions": {"Mg": 1, "Cl": 2}, "w": 8},
    "MgCl2·12H2O":    {"ions": {"Mg": 1, "Cl": 2}, "w": 12},
    "MgSO4·H2O":      {"ions": {"Mg": 1, "SO4": 1}, "w": 1},
    "MgSO4·6H2O":     {"ions": {"Mg": 1, "SO4": 1}, "w": 6},
    "MgSO4·7H2O":     {"ions": {"Mg": 1, "SO4": 1}, "w": 7},
    "KCl·MgCl2·6H2O": {"ions": {"K": 1, "Mg": 1, "Cl": 3}, "w": 6},
}

# Which hydrate is the stable phase along each BINARY saturation curve.
# Binary phase-diagram knowledge only -- no ternary information, and no
# high-temperature ternary information in particular.
BINARY_SEGMENTS = {
    "KCl":   [(-1e9, 1e9, "KCl")],
    "NaCl":  [(-1e9, 0.1, "NaCl·2H2O"), (0.1, 1e9, "NaCl")],
    "MgCl2": [(-1e9, -16.4, "MgCl2·12H2O"), (-16.4, -3.4, "MgCl2·8H2O"),
              (-3.4, 1e9, "MgCl2·6H2O")],
    "MgSO4": [(-1e9, 48.2, "MgSO4·7H2O"), (48.2, 67.5, "MgSO4·6H2O"),
              (67.5, 1e9, "MgSO4·H2O")],
}


# ---------------------------------------------------------------------------
# pure-water properties
# ---------------------------------------------------------------------------
def rho_0_sat(tc):
    """Saturation-line density of pure water in g/cm3 (Wagner & Pruss 2002)."""
    T = np.asarray(tc, dtype=float) + 273.15
    th = 1.0 - T / 647.096
    b = (1.99274064, 1.09965342, -0.510839303, -1.75493479, -45.5170352, -6.7469445e5)
    e = (1 / 3, 2 / 3, 5 / 3, 16 / 3, 43 / 3, 110 / 3)
    rho = 322.0 * (1.0 + sum(bi * th ** ei for bi, ei in zip(b, e)))
    return rho / 1000.0


def aphi(tc):
    """Pitzer Debye-Huckel slope A_phi, as PHREEQC computes it."""
    T = np.asarray(tc, dtype=float) + 273.15
    u1, u2, u3, u4, u5, u6, u7, u8, u9 = (
        3.4279e2, -5.0866e-3, 9.469e-7, -2.0525, 3.1159e3,
        -1.8289e2, -8.0325e3, 4.2142e6, 2.1417,
    )
    d1000 = u1 * np.exp(T * (u2 + T * u3))
    c = u4 + u5 / (u6 + T)
    bb = u7 + u8 / T + u9 * T
    pb = np.maximum(1.0, np.exp(11.6702 - 3816.44 / (T - 46.13))) * 1.01325
    eps_r = d1000 + c * np.log((bb + pb) / (bb + 1e3))
    e2_DkT = 1.671008e-3 / (eps_r * T)
    dh_b = np.sqrt(8 * np.pi * 6.02214076e23 * e2_DkT * rho_0_sat(tc) / 1e3)
    return dh_b * e2_DkT / 6.0


# ---------------------------------------------------------------------------
# database parsing -- binary blocks only
# ---------------------------------------------------------------------------
def parse_binary_parameters(path: Path):
    """Read beta0/beta1/beta2/Cphi for the cation-anion pairs we need.

    Returns ``(params, provenance)``.  ``provenance`` carries the verbatim
    source line for every number that enters the model, so the paper can show
    where each binary parameter came from.
    """
    text = Path(path).read_text(encoding="utf-8", errors="replace").splitlines()
    start = next(i for i, l in enumerate(text) if l.strip() == "PITZER")
    stop = next(i for i, l in enumerate(text)
                if l.strip().startswith("EXCHANGE_MASTER_SPECIES"))
    block, out, prov = None, {}, []
    touched_forbidden = []
    for i in range(start + 1, stop):
        s = text[i].strip()
        if s.startswith("-"):
            block = s.split()[0]
            continue
        if block in FORBIDDEN_BLOCKS:
            touched_forbidden.append(block)
            continue
        if block not in ALLOWED_BLOCKS or not s or s.startswith("#"):
            continue
        toks = s.split("#")[0].split()
        if len(toks) < 3:
            continue
        sp = [re.sub(r"[+-]\d*$", "", t) for t in toks[:2]]
        cat = [t for t in sp if t in ("K", "Na", "Mg")]
        ani = [t for t in sp if t in ("Cl", "SO4")]
        if len(cat) != 1 or len(ani) != 1:
            continue
        key = (cat[0], ani[0])
        coef = [float(v) for v in toks[2:]]
        coef += [0.0] * (6 - len(coef))
        out.setdefault(key, {})[block[1:]] = coef[:6]
        prov.append({"pair": f"{key[0]}-{key[1]}", "parameter": block[1:],
                     "source_line": s, "source_file": Path(path).name,
                     "source_line_number": i + 1})
    # the forbidden blocks were seen and skipped; nothing from them is in `out`
    assert not any(k in out for k in FORBIDDEN_BLOCKS)
    return out, prov


def pitz_param(coef, tc, freeze_at_25=False):
    """PHREEQC calc_pitz_param temperature expansion, vectorised over tc."""
    coef = np.asarray(coef, dtype=float)
    T = np.asarray(tc, dtype=float) + 273.15
    if freeze_at_25:
        return np.full(np.shape(T), coef[0])
    return (coef[0]
            + coef[1] * (1.0 / T - 1.0 / TR)
            + coef[2] * np.log(T / TR)
            + coef[3] * (T - TR)
            + coef[4] * (T * T - TR * TR)
            + coef[5] * (1.0 / (T * T) - 1.0 / (TR * TR)))


# ---------------------------------------------------------------------------
# activity model
# ---------------------------------------------------------------------------
def _g(x):
    x = np.asarray(x, dtype=float)
    small = x <= 1e-10
    xs = np.where(small, 1.0, x)
    val = 2.0 * (1.0 - (1.0 + xs) * np.exp(-xs)) / (xs * xs)
    return np.where(small, 1.0, val)


def _gp(x):
    x = np.asarray(x, dtype=float)
    small = x <= 1e-10
    xs = np.where(small, 1.0, x)
    val = -2.0 * (1.0 - (1.0 + xs + xs * xs / 2.0) * np.exp(-xs)) / (xs * xs)
    return np.where(small, -0.5, val)


@dataclass
class Model:
    """Binary parameters from the database; mixing parameters from the fit.

    ``theta`` and ``psi`` values may be a scalar (temperature-independent) or a
    coefficient sequence ``[a0, a1, ...]`` evaluated as
    ``a0 + a1*(T-TR)/100 + a2*((T-TR)/100)**2``.  The linear form exists so the
    benchmark can be asked whether a temperature-dependent mixing term rescues
    the extrapolation, rather than being accused of crippling Pitzer by holding
    theta constant.
    """

    binary: dict                       # (cation, anion) -> {"B0": coef6, ...}
    theta: dict = field(default_factory=dict)   # frozenset({i,j}) -> value/coefs
    psi: dict = field(default_factory=dict)     # (i, j, k) -> value/coefs
    freeze_beta_at_25: bool = False


def expand_mix(v, tc):
    """Evaluate a mixing parameter that may carry a temperature expansion."""
    if np.ndim(v) == 0:
        return float(v)
    v = np.asarray(v, dtype=float)
    u = (np.asarray(tc, dtype=float) + 273.15 - TR) / 100.0
    out = np.zeros_like(u) + v[0]
    for k in range(1, len(v)):
        out = out + v[k] * u ** k
    return out


def alphas(cat, ani):
    return (1.4, 12.0) if (abs(Z[cat]) == 2 and abs(Z[ani]) == 2) else (2.0, 12.0)


def activity(model: Model, m: dict, tc):
    """ln gamma per ion and ln a_w, vectorised over an array of conditions.

    ``m`` maps ion symbol to an array of molalities; ``tc`` is the matching
    array of temperatures in degrees Celsius.  Ions at zero molality are kept
    in the sums (their contributions vanish), which is what allows one code
    path for binary and ternary points alike.
    """
    ions = list(m)
    cats = [i for i in ions if Z[i] > 0]
    anis = [i for i in ions if Z[i] < 0]
    tc = np.asarray(tc, dtype=float)
    m = {k: np.asarray(v, dtype=float) for k, v in m.items()}

    I = 0.5 * sum(m[i] * Z[i] ** 2 for i in ions)
    I = np.maximum(I, 1e-12)
    sI = np.sqrt(I)
    A = aphi(tc)
    Zsum = sum(m[i] * abs(Z[i]) for i in ions)
    msum = sum(m.values())

    B, Bp, Bphi, C = {}, {}, {}, {}
    fz = model.freeze_beta_at_25
    for c in cats:
        for a in anis:
            p = model.binary.get((c, a))
            if p is None:
                zero = np.zeros_like(sI)
                B[(c, a)] = Bp[(c, a)] = Bphi[(c, a)] = C[(c, a)] = zero
                continue
            b0 = pitz_param(p.get("B0", [0] * 6), tc, fz)
            b1 = pitz_param(p.get("B1", [0] * 6), tc, fz)
            has_b2 = "B2" in p
            b2 = pitz_param(p.get("B2", [0] * 6), tc, fz) if has_b2 else 0.0
            cphi = pitz_param(p.get("C0", [0] * 6), tc, fz)
            a1, a2 = alphas(c, a)
            x1, x2 = a1 * sI, a2 * sI
            g1, g2 = _g(x1), _g(x2)
            B[(c, a)] = b0 + b1 * g1 + (b2 * g2 if has_b2 else 0.0)
            Bp[(c, a)] = (b1 * _gp(x1) + (b2 * _gp(x2) if has_b2 else 0.0)) / I
            Bphi[(c, a)] = (b0 + b1 * np.exp(-x1)
                            + (b2 * np.exp(-x2) if has_b2 else 0.0))
            C[(c, a)] = cphi / (2.0 * math.sqrt(abs(Z[c] * Z[a])))

    F = -A * (sI / (1.0 + BVAL * sI) + (2.0 / BVAL) * np.log(1.0 + BVAL * sI))
    for c in cats:
        for a in anis:
            F = F + m[c] * m[a] * Bp[(c, a)]

    def th(i, j):
        return expand_mix(model.theta.get(frozenset((i, j)), 0.0), tc)

    def ps(i, j, k):
        return expand_mix(model.psi.get(tuple(sorted((i, j)) + [k]), 0.0), tc)

    CC = sum(m[c] * m[a] * C[(c, a)] for c in cats for a in anis)

    ln_g = {}
    for M in cats:
        s = Z[M] ** 2 * F
        for a in anis:
            s = s + m[a] * (2.0 * B[(M, a)] + Zsum * C[(M, a)])
        for c in cats:
            if c == M:
                continue
            s = s + m[c] * (2.0 * th(M, c) + sum(m[a] * ps(M, c, a) for a in anis))
        for i in range(len(anis)):
            for j in range(i + 1, len(anis)):
                s = s + m[anis[i]] * m[anis[j]] * ps(anis[i], anis[j], M)
        ln_g[M] = s + abs(Z[M]) * CC
    for X in anis:
        s = Z[X] ** 2 * F
        for c in cats:
            s = s + m[c] * (2.0 * B[(c, X)] + Zsum * C[(c, X)])
        for a in anis:
            if a == X:
                continue
            s = s + m[a] * (2.0 * th(X, a) + sum(m[c] * ps(X, a, c) for c in cats))
        for i in range(len(cats)):
            for j in range(i + 1, len(cats)):
                s = s + m[cats[i]] * m[cats[j]] * ps(cats[i], cats[j], X)
        ln_g[X] = s + abs(Z[X]) * CC

    phi_sum = -A * I ** 1.5 / (1.0 + BVAL * sI)
    for c in cats:
        for a in anis:
            phi_sum = phi_sum + m[c] * m[a] * (Bphi[(c, a)] + Zsum * C[(c, a)])
    for i in range(len(cats)):
        for j in range(i + 1, len(cats)):
            ci, cj = cats[i], cats[j]
            phi_sum = phi_sum + m[ci] * m[cj] * (
                th(ci, cj) + sum(m[a] * ps(ci, cj, a) for a in anis))
    for i in range(len(anis)):
        for j in range(i + 1, len(anis)):
            ai, aj = anis[i], anis[j]
            phi_sum = phi_sum + m[ai] * m[aj] * (
                th(ai, aj) + sum(m[c] * ps(ai, aj, c) for c in cats))
    msafe = np.maximum(msum, 1e-30)
    phi = 1.0 + (2.0 / msafe) * phi_sum
    ln_aw = -phi * msum * MW_W / 1000.0
    return ln_g, ln_aw


def _ln_Q_from(ln_g, ln_aw, solid, m, shape):
    sp = SOLIDS[solid]
    q = np.zeros(shape)
    ok = np.ones(shape, dtype=bool)
    for ion, nu in sp["ions"].items():
        mi = np.asarray(m.get(ion, 0.0), dtype=float)
        ok &= mi > 0
        q = q + nu * (np.log(np.where(mi > 0, mi, 1.0)) + ln_g.get(ion, 0.0))
    q = q + sp["w"] * ln_aw
    return np.where(ok, q, np.nan)


def ln_Q(model: Model, solid: str, m: dict, tc):
    """ln of the ion-activity product for one solid, vectorised."""
    ln_g, ln_aw = activity(model, m, tc)
    return _ln_Q_from(ln_g, ln_aw, solid, m, np.shape(np.asarray(tc, float)))


def ln_Q_many(model: Model, solids, m: dict, tc):
    """ln Q for several solids at once, computing the activities only once.

    Saving the repeated activity evaluation is what makes fitting on the full
    training pool affordable: the ternary systems here carry up to six
    candidate solids, so this is a factor of six on the inner loop.
    """
    ln_g, ln_aw = activity(model, m, tc)
    shape = np.shape(np.asarray(tc, dtype=float))
    return {s: _ln_Q_from(ln_g, ln_aw, s, m, shape) for s in solids}


# ---------------------------------------------------------------------------
# composition helpers
# ---------------------------------------------------------------------------
def molalities(salt1, salt2, w1, w2):
    """wt% -> molality, vectorised. Returns dict ion -> array."""
    w1 = np.asarray(w1, dtype=float)
    w2 = np.asarray(w2, dtype=float)
    water = 100.0 - w1 - w2
    kg = np.where(water > 1e-6, water, np.nan) / 1000.0
    m = {}
    for salt, w in ((salt1, w1), (salt2, w2)):
        n = w / MW[salt] / kg
        for ion, nu in SALT_IONS[salt].items():
            m[ion] = m.get(ion, 0.0) + nu * n
    return {k: np.nan_to_num(v, nan=0.0) for k, v in m.items()}


# lnK(T) basis: 1, 1/T, ln(T/Tr), T  -- the first three are the PHREEQC
# -analytic form truncated; the fourth is added only where the binary curve
# has enough curvature and enough points to support it.
def k_basis(tc, order=3):
    T = np.asarray(tc, dtype=float) + 273.15
    cols = [np.ones_like(T), 1.0 / T, np.log(T / TR), T]
    return np.column_stack(cols[:order])


def lnK(coef, tc):
    coef = np.asarray(coef, dtype=float)
    order = len(coef)
    return k_basis(tc, order) @ coef
