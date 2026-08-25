# -*- coding: utf-8 -*-
"""BARC: boundary-anchored reduced coordinates for high-temperature ternary SLE.

Public entry points
-------------------
:mod:`barc.protocol_data`
    System registry, split-temperature partitioning and fold assignment.
:mod:`barc.boundary_models`
    Binary saturation boundaries w1,sat(T) and w2,sat(T).
:mod:`barc.reduced_coordinates`
    Reduced coordinates u, v, reference shape phi(u) and the adaptive weight
    lambda(T).
:mod:`barc.boundary_anchoring`
    Inference-stage wrapper that applies the BARC constraint to a trained
    unconstrained network without retraining it.
:mod:`barc.screening`
    Robust-TV consistency screening and the three statistical baselines.
:mod:`barc.pitzer`
    Pitzer ion-interaction baseline under matched information budgets.
"""
from __future__ import annotations

__version__ = "1.0.0"
__all__ = ["__version__"]
