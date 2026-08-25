# barc-ternary-sle: Boundary-Anchored Reduced Coordinates for High-Temperature Ternary Solid–Liquid Equilibrium Extrapolation

[![Python 3.10](https://img.shields.io/badge/Python-3.10-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.3.1-orange.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

Official implementation of **BARC** (boundary-anchored reduced coordinates), a
method that turns the comparatively accessible high-temperature *binary*
saturation boundary into an inference-stage constraint on *ternary* solubility
isotherm extrapolation, together with the Robust-TV data-consistency screener and
the Pitzer ion-interaction baseline used for comparison.

---

## Overview

High-temperature ternary solid–liquid equilibrium (SLE) data are scarce because
the experiments need pressure-resistant apparatus, some salts hydrolyse on
heating, and reaching true equilibrium takes long hold times. Low-temperature
ternary data, by contrast, are relatively complete, and so are binary salt–water
saturation curves at high temperature. BARC exploits exactly that asymmetry.

In a ternary salt–water system the solubility isotherm degenerates into the
corresponding binary saturation curve as either salt concentration goes to zero,
so the two binary saturation concentrations are physical endpoints of the ternary
composition space at every temperature. BARC:

1. **Anchors the endpoints.** The ternary composition is rescaled into reduced
   coordinates `u = w1 / w1,sat(T)` and `v = w2 / w2,sat(T)`, in which the binary
   limits are the fixed points `(0,1)` and `(1,0)` at any temperature.
2. **Builds a reference shape from low-temperature data only.** Binned medians of
   `v` over `u` give a training-fold-specific reference shape `phi(u)` and its
   dispersion `sigma_phi`.
3. **Shrinks adaptively at inference.** The normalised network shape `s(T,u)` is
   blended with `phi(u)` through a weight `lambda(T)` that decreases as the
   prediction drifts outside the shape variation the low-temperature data
   support. The model is **not retrained**, and no high-temperature ternary
   composition is used for calibration.

The repository also contains:

- **Robust-TV**, a phase-equilibrium-structure-guided consistency screener that
  fits a robust tensor-product B-spline surface with a Huber loss and an L1
  second-order total-variation penalty, so genuine slope kinks at co-saturation
  points survive while inconsistent records are flagged. It reads only
  `T`, `w1`, `w2` and the source identifier — never solid-phase labels.
- **A Pitzer baseline** evaluated on the *same frozen test rows* with the *same
  metric definitions*, under two explicitly stated information budgets
  (Protocol A / Protocol B) and two phase-selection rules
  (`unrestricted` / `binary_window`).

Systems studied:

| System | Split T | Frozen test rows | Frozen test T range |
|---|---|---|---|
| KCl–NaCl–H₂O | 50 °C | 353 | 54.5–200 °C |
| KCl–MgCl₂–H₂O | 100 °C | 112 | 105–220 °C |
| MgCl₂–MgSO₄–H₂O | 50 °C | 254 | 52.6–193 °C |

---

## Repository Structure

```
barc-ternary-sle/
├── src/
│   └── barc/
│       ├── __init__.py
│       ├── bootstrap.py                 # sys.path setup for the vendored modules
│       ├── protocol_data.py             # system registry, split-T partition, folds
│       ├── boundary_models.py           # binary saturation boundaries w1,sat(T), w2,sat(T)
│       ├── reduced_coordinates.py       # u, v, phi(u), sigma_phi, lambda(T)  [BARC core]
│       ├── boundary_anchoring.py        # inference-stage wrapper around a trained network
│       ├── dnn_trainer.py               # unconstrained DNN training loop
│       ├── metrics.py                   # R2 / RMSE / MAE and coverage statistics
│       ├── model_store.py               # checkpoint and scaler persistence
│       ├── ablation_data.py             # arm bookkeeping for the paired protocol
│       ├── screening/
│       │   ├── base.py                  # shared contract, status attachment
│       │   ├── robust_tv.py             # Robust-TV criterion  [screening core]
│       │   ├── thresholds.py            # sigma_LOIO, sigma_R and the threshold tau
│       │   ├── baselines.py             # temperature-binned Z-score, IQR, LOF
│       │   └── registry.py              # screener lookup
│       ├── pitzer/
│       │   ├── core.py                  # vectorised activity model, pitzer.dat parser
│       │   ├── benchmark.py             # Protocol A/B, phase rules, metrics
│       │   └── selfcheck.py             # A_phi, water density, parser assertions
│       └── vendor/                      # authors' own modules, vendored (see NOTICE.md)
├── experiments/
│   ├── normalise_source_labels.py       # PDF file names -> stable handbook identifiers
│   ├── run_screening.py                 # screen the pool once, freeze it, then split
│   ├── run_dnn_barc.py                  # unconstrained DNN and BARC, 5 folds x 3 seeds
│   ├── run_pitzer_benchmark.py          # Pitzer under both information budgets
│   ├── run_freeze_vs_refit.py           # component-exchange test (Section 3.4)
│   ├── collect_pitzer_results.py        # assemble the Pitzer result tables
│   └── check_test_set_identity.py       # assert DNN and Pitzer share the test rows
├── figures/
│   ├── make_all.py                      # render every panel
│   ├── figstyle.py                      # shared style
│   ├── export_lambda.py                 # export the lambda(T) trajectories
│   ├── panels/                          # one module per figure
│   └── data/                            # the exact arrays behind each panel
├── data/
│   ├── README.md                        # source handbooks, column definitions
│   ├── binary/                          # binary saturation curves (4 salt-water systems)
│   └── ternary/<SYSTEM>/{screened,unscreened}/
│       ├── master_dataset.csv           # every record, with the screening verdict
│       ├── low_temperature_train.csv    # fitting pool below the split temperature
│       └── high_temperature_test.csv    # frozen test rows above it
├── models/binary/                       # pretrained binary boundary models (.pth)
├── results/                             # reported metrics (regenerated at runtime)
├── docs/
│   ├── code_paper_mapping.md            # manuscript symbol <-> code identifier
│   └── data_availability.md             # provenance and redistribution
├── requirements.txt
├── environment.yml
├── README.md
├── LICENSE
└── CITATION.cff
```

---

## Installation

Python 3.10 is recommended.

**Option A — pip:**

```bash
git clone <REPOSITORY-URL>
cd barc-ternary-sle
python -m venv .venv && source .venv/bin/activate   # optional
pip install -r requirements.txt
```

**Option B — conda:**

```bash
conda env create -f environment.yml
conda activate barc-ternary-sle
```

Verify the installation:

```bash
PYTHONPATH=src python -c "import barc; print(barc.__version__)"
```

The Pitzer benchmark additionally needs the PHREEQC thermodynamic database file
`pitzer.dat`, which is distributed with PHREEQC 3.9.0 by the U.S. Geological
Survey and is **not** redistributed here. Only the binary `-B0/-B1/-B2/-C0`
blocks are read; `-THETA`, `-PSI`, `-LAMBDA` and `-ZETA` are refused by the
parser, which `selfcheck.py` asserts.

---

## Quick Start

```python
import numpy as np
from barc.protocol_data import SYSTEM_REGISTRY
from barc.boundary_models import build_boundary_teachers
from barc.boundary_anchoring import wrap_with_ldpc_v2

spec = SYSTEM_REGISTRY["MgCl2_MgSO4_H2O"]

# 1. Binary saturation boundaries w1,sat(T) and w2,sat(T)
teachers = build_boundary_teachers(
    spec, train_frame, binary_raw_dir="data/binary",
)

# 2. Wrap an already-trained unconstrained network. No retraining takes place:
#    the constraint is applied at inference only.
barc_predict = wrap_with_ldpc_v2(
    base_model, x_scaler, y_scaler,
    input_teacher=teachers.input_teacher,     # w1,sat(T)
    output_teacher=teachers.output_teacher,   # w2,sat(T)
    train_frame=train_frame,                  # low-temperature rows -> phi(u)
)

# 3. Predict on the frozen high-temperature test rows
X_test = np.column_stack([T_test, w1_test])   # [T/degC, w1/wt%]
w2_pred = barc_predict(X_test)                # w2/wt%
```

> **Naming note.** The BARC constraint is called `ldpc` inside the source
> (`wrap_with_ldpc_v2`, arm codes `S11_*`). Identifiers were deliberately **not**
> renamed, so that the released code is byte-for-byte the code that produced the
> reported numbers. `docs/code_paper_mapping.md` is the bridge between the
> manuscript's notation and the code's.

---

## Reproducing the Experiments

All scripts are run from the project root.

```bash
export PYTHONPATH=src

# 1. Screen the record pool once, freeze it, then split by temperature.
python experiments/run_screening.py --out data/ternary

# 2. Unconstrained DNN (arm S10_NONE) and BARC (arm S11_NONE):
#    5 whole-isotherm folds x 3 seeds = 15 runs per system and method.
python experiments/run_dnn_barc.py --output-dir results/dnn_barc

# 3. Pitzer baseline under Protocol A and Protocol B, both phase-selection rules.
python experiments/run_pitzer_benchmark.py \
    --repo-root . \
    --pitzer-dat /path/to/phreeqc-3.9.0/database/pitzer.dat \
    --out results/pitzer

# 4. Assert that the DNN and Pitzer sides were scored on identical test rows.
python experiments/check_test_set_identity.py --repo-root . --results results/pitzer

# 5. Component-exchange test behind the KCl-MgCl2-H2O diagnosis (Section 3.4).
python experiments/run_freeze_vs_refit.py --results results/pitzer

# 6. Render the figures.
python figures/make_all.py
```

Seeds are fixed at 17, 42 and 73. The frozen high-temperature test set never
enters parameter updates, hyperparameter selection, checkpoint selection,
reference-shape construction, or screening threshold calibration.

---

## Data

| Path | Contents |
|---|---|
| `data/binary/*.xlsx` | Binary saturation curves for NaCl–H₂O, KCl–H₂O, MgCl₂–H₂O and MgSO₄–H₂O; columns `T/°C`, `solubility` (wt%) |
| `data/ternary/<SYSTEM>/unscreened/` | The full compiled pool, before consistency screening |
| `data/ternary/<SYSTEM>/screened/` | The same pool after Robust-TV, with `cleaning_status` per record |
| `results/screening/<SYSTEM>/` | Per-record screening residual, threshold and verdict |

Record counts, which reproduce Table 1 of the manuscript:

| System | Compiled records | Test rows before screening | Frozen test rows |
|---|---|---|---|
| KCl–NaCl–H₂O | 807 | 356 | 353 |
| KCl–MgCl₂–H₂O | 557 | 141 | 112 |
| MgCl₂–MgSO₄–H₂O | 973 | 303 | 254 |

Ternary records are transcribed from four published solubility handbooks:

| Handbook | Records |
|---|---|
| Zdanovskii et al., *Spravochnik...*, Vol. 1 Ternary systems, Goskhimizdat 1953 | 1195 |
| Pel'sh (ed.), *Spravochnik...*, 2nd ed., Vol. 1 Book 2, Khimiya 1973 | 813 |
| Linke, *Solubilities: Inorganic and Metal-Organic Compounds*, 4th ed. Vol. 2 (K–Z), ACS 1965 | 305 |
| Seidell, *Solubilities of Inorganic and Organic Compounds*, 2nd ed., Van Nostrand 1919 | 24 |

`source_handbook_id`, `source_handbook`, `verified_printed_page` and
`verified_source_reference` in `master_dataset.csv` carry the handbook, its full
reference, the printed page and the primary study for every row. See
[`data/README.md`](data/README.md) for the per-system breakdown and column
definitions, and [`docs/data_availability.md`](docs/data_availability.md) for
provenance and redistribution terms.

---

## System Requirements

| Component | Version |
|---|---|
| Python | 3.10 |
| PyTorch | 2.3.1 |
| NumPy | 2.2.6 |
| pandas | 2.3.0 |
| SciPy | 1.15.2 |
| scikit-learn | 1.7.0 |
| matplotlib | 3.9.2 |
| openpyxl | 3.1.5 |

External data file (not redistributed): PHREEQC 3.9.0 `pitzer.dat`.

The networks are small (2–32–32–32–1). A GPU is optional; the full 5 folds × 3
seeds × 3 systems protocol runs on CPU, and the whole Pitzer benchmark takes a
few minutes on one core.

---

## Data and Code Availability

The source code, the compiled ternary and binary datasets, and the complete model
predictions are available at `TODO` and permanently archived at `TODO`.

---

## Citation

If you use this code, please cite the software (see `CITATION.cff`) and the
associated paper:

```bibtex
@article{wang_barc_2026,
  title   = {High-Temperature Ternary Solubility Extrapolation under Data
             Scarcity: Constraints from Binary Saturation Boundaries and
             Comparison with Pitzer Modeling},
  author  = {Wang, Yuan and Yuan, Shuaiying and Wang, Tiancheng and Du, Jindi and
             Chen, Qian and Li, Song and Zhang, Weidong and Liu, Dahuan},
  year    = {2026},
  note    = {Manuscript under review}
}
```

---

## License

This project is licensed under the MIT License. See [LICENSE](LICENSE) for
details.
