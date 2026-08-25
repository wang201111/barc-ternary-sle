#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Normalise the data-source labels in the released datasets.

The compiled tables originally recorded the *file name* of the scanned PDF each
record was transcribed from (``zdanovsky``, ``geokniga``, ``archive_book`` and so
on). File names are not stable identifiers and mean nothing to a reader. This
script replaces them with a stable source key and adds the full bibliographic
reference of the handbook alongside it.

Two columns are written:

``source_handbook_id``
    Stable key, ``<first author or editor><year>_<volume>``.
``source_handbook``
    Full bibliographic reference of the handbook.

The original column ``verified_pdf_source`` is dropped, since the PDF file names
it held are local artefacts of the transcription work.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

# PDF file-name label -> stable source key
LABEL_TO_ID = {
    "zdanovsky": "zdanovsky1953_v1",
    "Zdanovsky": "zdanovsky1953_v1",
    "geokniga": "pelsh1973_v1b2",
    "geokniga-trehkomponentnye-sistemy": "pelsh1973_v1b2",
    "archive_book": "linke1965_v2",
    "archive": "linke1965_v2",
    "inorganic_organic_solubility": "seidell1919_2ed",
}

# stable source key -> full bibliographic reference
ID_TO_REFERENCE = {
    "zdanovsky1953_v1": (
        "Zdanovskii AB, Liakhovskaia EI, Shleimovich RE, et al. "
        "Spravochnik eksperimental'nykh dannykh po rastvorimosti "
        "mnogokomponentnykh vodno-solevykh sistem "
        "[Handbook of experimental solubility data for multicomponent "
        "water-salt systems]. Vol. 1: Ternary systems. "
        "Leningrad-Moscow: Goskhimizdat; 1953. 671 p. Russian."
    ),
    "pelsh1973_v1b2": (
        "Pel'sh AD, editor. Spravochnik eksperimental'nykh dannykh po "
        "rastvorimosti mnogokomponentnykh vodno-solevykh sistem "
        "[Handbook of experimental solubility data for multicomponent "
        "water-salt systems]. 2nd ed., revised and enlarged. "
        "Vol. 1: Ternary systems, Book 2. Leningrad: Khimiya; 1973. "
        "p. 569-1070. Russian."
    ),
    "linke1965_v2": (
        "Linke WF. Solubilities: inorganic and metal-organic compounds. "
        "A compilation of solubility data from the periodical literature. "
        "4th ed. Vol. 2: K-Z. A revision and continuation of the compilation "
        "originated by Atherton Seidell. Washington (DC): American Chemical "
        "Society; 1965."
    ),
    "seidell1919_2ed": (
        "Seidell A. Solubilities of inorganic and organic compounds. "
        "A compilation of quantitative solubility data from the periodical "
        "literature. 2nd ed. New York: D. Van Nostrand; 1919."
    ),
}

TARGET_GLOBS = (
    "data/ternary/*/*/*.csv",
    "results/screening/*/*.csv",
)


def normalise(frame: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Replace the PDF file-name column with the stable source columns."""
    if "verified_pdf_source" not in frame.columns:
        return frame, 0
    raw = frame["verified_pdf_source"].astype(str).str.strip()
    unknown = sorted(set(raw) - set(LABEL_TO_ID) - {"nan", ""})
    if unknown:
        raise ValueError(f"Unmapped source labels: {unknown}")
    ids = raw.map(LABEL_TO_ID)
    position = frame.columns.get_loc("verified_pdf_source")
    frame = frame.drop(columns=["verified_pdf_source"])
    frame.insert(position, "source_handbook", ids.map(ID_TO_REFERENCE))
    frame.insert(position, "source_handbook_id", ids)
    return frame, int(ids.notna().sum())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("."))
    args = parser.parse_args()

    total = 0
    for pattern in TARGET_GLOBS:
        for path in sorted(args.root.glob(pattern)):
            frame = pd.read_csv(path, low_memory=False)
            frame, n = normalise(frame)
            if n:
                frame.to_csv(path, index=False)
                total += n
                print(f"  {path}  ({n} rows)")
    print(f"rows relabelled: {total}")


if __name__ == "__main__":
    main()
