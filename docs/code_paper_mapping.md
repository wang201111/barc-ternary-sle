# Mapping between the manuscript and this repository

Identifiers in the source were not renamed to match the manuscript's notation, so
that the released code is the code that produced the reported numbers. This
document is the bridge.

## 1. Method names

| Manuscript | Code | Location |
|---|---|---|
| BARC (boundary-anchored reduced coordinates) | `ldpc_reduced`, `wrap_with_ldpc_v2`, `build_corrector` | `src/barc/reduced_coordinates.py`, `src/barc/boundary_anchoring.py` |
| Robust-TV consistency screening | `RobustTVCleaner` | `src/barc/screening/robust_tv.py` |
| temperature-binned robust Z-score | `zscore` | `src/barc/screening/baselines.py` |
| interquartile range (IQR) | `iqr` | `src/barc/screening/baselines.py` |
| local outlier factor (LOF) | `lof` | `src/barc/screening/baselines.py` |
| unconstrained DNN | arm `S10_NONE` | `results/dnn_barc/` |
| BARC | arm `S11_NONE` | `results/dnn_barc/` |
| Pitzer, Protocol A / Protocol B | `--protocols A,B` | `src/barc/pitzer/benchmark.py` |

The arm code is `S<screening><anchoring>_<augmentation>`: `S10` is screening on
and anchoring off, `S11` is both on. `S00` and `S01` are the corresponding
unscreened arms, retained in the result tables but not reported in the paper.

## 2. Symbols

| Manuscript | Code |
|---|---|
| *u*, *v* (reduced coordinates) | `u`, `v` in `reduced_coordinates.py` |
| *φ*(*u*) (reference shape) | `shape.phi`, knots in `lambda_curve_manifest.json` |
| *σ*<sub>φ</sub> (shape dispersion scale) | `shape.sigma`, `sigma_phi` |
| *d*(*T*) (prediction drift) | `drift` |
| *d*<sub>ex</sub>(*T*) (out-of-domain drift) | `excess` |
| *λ*(*T*) (adaptive constraint weight) | `lambda`, `_lam_T` |
| *w*<sub>1,sat</sub>(*T*), *w*<sub>2,sat</sub>(*T*) | `input_teacher`, `output_teacher` |
| *τ* (screening threshold) | `tau` in `screening/thresholds.py` |
| *σ*<sub>LOIO</sub> | `sigma_loio` |
| *σ*<sub>R</sub> | `sigma_r` |
| split temperature | `split_T_C`, `split_temperature_C` |
| Δ*<sub>s</sub>* (saturation envelope) | `si`, `envelope` in `pitzer/benchmark.py` |
| ln *K*<sub>s</sub>(*T*) | `lnK`, `single_salt_lnK_models` |

## 3. Where each reported number lives

### Table 1 (database coverage and frozen protocol)

Row counts are reproduced by the files themselves:
`data/ternary/<SYSTEM>/unscreened/master_dataset.csv` (807 / 557 / 973),
`.../unscreened/high_temperature_test.csv` (356 / 141 / 303) and
`.../screened/high_temperature_test.csv` (353 / 112 / 254).

### Table 2 and Table 3 (DNN and BARC)

`results/dnn_barc/summary_by_system_arm.csv`, columns `test_r2_mean`,
`test_r2_std`, `test_rmse_mean`, `test_mae_mean`. Rows `S10_NONE` give the
unconstrained DNN, rows `S11_NONE` give BARC. `results/dnn_barc/runs_all.csv`
holds the individual runs behind those aggregates.

### Pitzer columns

`results/pitzer/main_text_table.csv`. Select on `protocol` (A or B) and
`phase_rule` (`binary_window` or `unrestricted`); read `test_r2`, `test_rmse`,
`test_mae`. The MgCl₂–MgSO₄–H₂O rows appear twice, once per split temperature
(50 and 100 °C); the paper reports 50 in the main comparison and 100 as the
control.

### Phase-selection breakdown (Section 3.4, Fig. 7)

`results/pitzer/phase_selection_all.csv`, and the aggregated form used in the
figures at `figures/data/fig5b_phase_occupancy.csv`. The NaCl·2H₂O row for
KCl–NaCl–H₂O under Protocol A / `unrestricted` gives `n = 20`, `T_min = 108.5`,
`T_max = 200.0`, `mae = 37.6` — that is, the phase is selected for 20 of the 353
frozen test rows, which lie between 108.5 and 200 °C, and not over the whole
54.5–200 °C test range.

### Component-exchange test (Section 3.4, KCl–MgCl₂–H₂O)

`experiments/run_freeze_vs_refit.py` writes
`results/pitzer/component_exchange.csv`, with one row per combination of
`single_salt_lnK_from` and `mixing_terms_from`.

### lambda(T)

`figures/data/lambda_curve_all_systems.csv` holds the temperature grid with
`drift`, `sigma_phi`, `excess` and `lambda` for one representative run per
system; `figures/data/lambda_curve_manifest.json` records which fold and seed
each curve comes from, together with `lambda_min` and the reference-shape knots.

These curves are single representative runs, not an average over the 15 runs.
Any statement in the manuscript about lambda is phrased accordingly.

## 4. Known differences between the manuscript text and this code

Listed here rather than silently reconciled, because the released code makes them
visible.

1. **Training length.** The manuscript states that each run lasted 3000 epochs.
   The trainer uses early stopping (`min_epochs=100`, `patience=150`,
   `TrainerConfig` in `src/barc/dnn_trainer.py`) with a 3000-epoch ceiling. In
   `results/dnn_barc/runs_all.csv`, most runs have `best_epoch = 2999` and a
   minority stop earlier.

2. **Leave-one-out cross-validation.** The manuscript uses the term for two
   different procedures: the leave-one-isotherm-out error behind
   *σ*<sub>LOIO</sub> (`screening/thresholds.py`) and the point-wise
   leave-one-out selection of the ln K(T) term count in the Pitzer baseline
   (`pitzer/benchmark.py`). They operate at different granularity.

3. **Method naming.** The manuscript calls the method BARC throughout; the source
   calls it `ldpc` (see Section 1 of this document).

## 5. Scope of this release

The working repository behind this project also contains a fourth ternary system
(K₂SO₄–MgSO₄–H₂O), three generative data-augmentation arms (DDPM, WGAN, CNSF) and
an earlier screening criterion (RMTS). None of these is reported in the
manuscript, and none is included here. What is released is exactly the pipeline
that produced the reported numbers: three systems, four screening criteria, the
unconstrained DNN, BARC, and the Pitzer baseline under two protocols and two
phase-selection rules.
