#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Run the Pitzer baseline under both information budgets.

Wraps :mod:`barc.pitzer.benchmark` so that the benchmark is launched the same
way as the other experiments in this repository, from the project root.

Protocols
---------
A
    No information above the split temperature. The single-salt ln K(T) curves
    are fitted only from binary saturation data at T <= T_split.
B
    The single-salt ln K(T) curves use the whole binary saturation curve. No
    ternary datum above the split temperature is used in either protocol.

Phase-selection rules
---------------------
``unrestricted``
    Every candidate solid may form at every temperature.
``binary_window``
    Each hydrate may form only inside the temperature window in which it is the
    stable phase of its own binary system.

Example
-------
    python experiments/run_pitzer_benchmark.py \
        --repo-root . \
        --pitzer-dat /path/to/phreeqc-3.9.0/database/pitzer.dat \
        --out results/pitzer
"""
from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from barc.pitzer.benchmark import main  # noqa: E402

if __name__ == "__main__":
    main()
