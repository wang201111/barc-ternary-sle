# -*- coding: utf-8 -*-
"""Pitzer ion-interaction baseline evaluated under stated information budgets.

:mod:`barc.pitzer.core`
    Vectorised activity model, PHREEQC ``pitzer.dat`` parser and ln Q.
:mod:`barc.pitzer.benchmark`
    Protocol A / B runs, phase-selection rules and metric reporting.
:mod:`barc.pitzer.selfcheck`
    Assertions on A_phi(T), water density, the database parser and the
    vectorised/scalar agreement.
"""
from __future__ import annotations

__all__ = ["core", "benchmark", "selfcheck"]
