# -*- coding: utf-8 -*-
"""Path bootstrap for the BARC package.

The vendored modules under :mod:`barc.vendor` keep their original flat import
style (``from binary_predictor import BinaryPredictor``), so that directory has
to sit directly on ``sys.path``. Importing this module installs the required
paths and exposes the project's default directory layout.

Import this module before importing anything that touches the vendored code.
"""
from __future__ import annotations

import sys
from pathlib import Path

# src/barc/bootstrap.py -> project root is three parents up
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent.parent
SRC_DIR: Path = PROJECT_ROOT / "src"
VENDOR_DIR: Path = SRC_DIR / "barc" / "vendor"

DEFAULT_TERNARY_DATA_DIR: Path = PROJECT_ROOT / "data" / "ternary"
DEFAULT_BINARY_RAW_DIR: Path = PROJECT_ROOT / "data" / "binary"
DEFAULT_BINARY_MODEL_DIR: Path = PROJECT_ROOT / "models" / "binary"
DEFAULT_RESULTS_DIR: Path = PROJECT_ROOT / "results"


def install_paths() -> None:
    """Insert the source and vendor directories at the front of ``sys.path``."""
    for candidate in (SRC_DIR, VENDOR_DIR):
        text = str(candidate)
        if not candidate.exists():
            raise RuntimeError(
                f"Required directory is missing: {candidate}. "
                "The project tree was not unpacked correctly."
            )
        if text not in sys.path:
            sys.path.insert(0, text)


install_paths()
