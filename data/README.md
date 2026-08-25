# Data

## Source handbooks

Every ternary record carries the handbook it was transcribed from in
`source_handbook_id`, the full bibliographic reference in `source_handbook`, the
printed page in `verified_printed_page`, and the primary study the handbook
itself cites in `verified_source_reference`. Any individual value can therefore
be traced back to the original publication.

| `source_handbook_id` | Handbook | Records | Printed pages used |
|---|---|---|---|
| `zdanovsky1953_v1` | Zdanovskii AB, Liakhovskaia EI, Shleimovich RE, et al. *Spravochnik eksperimental'nykh dannykh po rastvorimosti mnogokomponentnykh vodno-solevykh sistem* [Handbook of experimental solubility data for multicomponent water–salt systems]. Vol. 1: Ternary systems. Leningrad–Moscow: Goskhimizdat; 1953. 671 p. Russian. | 1195 | 144–436 |
| `pelsh1973_v1b2` | Pel'sh AD, editor. *Spravochnik eksperimental'nykh dannykh po rastvorimosti mnogokomponentnykh vodno-solevykh sistem*. 2nd ed., revised and enlarged. Vol. 1: Ternary systems, Book 2. Leningrad: Khimiya; 1973. p. 569–1070. Russian. | 813 | 53–931 |
| `linke1965_v2` | Linke WF. *Solubilities: Inorganic and Metal-Organic Compounds. A Compilation of Solubility Data from the Periodical Literature*. 4th ed. Vol. 2: K–Z. A revision and continuation of the compilation originated by Atherton Seidell. Washington (DC): American Chemical Society; 1965. | 305 | 141–526 |
| `seidell1919_2ed` | Seidell A. *Solubilities of Inorganic and Organic Compounds. A Compilation of Quantitative Solubility Data from the Periodical Literature*. 2nd ed. New York: D. Van Nostrand; 1919. | 24 | 521 |
| | **Total** | **2337** | |

Records per system and handbook:

| Handbook | KCl–NaCl–H₂O | KCl–MgCl₂–H₂O | MgCl₂–MgSO₄–H₂O | Total |
|---|---|---|---|---|
| `zdanovsky1953_v1` | 649 | 179 | 367 | 1195 |
| `pelsh1973_v1b2` | 0 | 324 | 489 | 813 |
| `linke1965_v2` | 134 | 54 | 117 | 305 |
| `seidell1919_2ed` | 24 | 0 | 0 | 24 |
| **Total** | **807** | **557** | **973** | **2337** |

## Directory layout

```
data/
├── binary/                          binary saturation curves, one file per salt
│   ├── NaCl_H2O.xlsx                columns: T/degC, solubility (wt%)
│   ├── KCl_H2O.xlsx
│   ├── MgCl2_H2O.xlsx
│   └── MgSO4_H2O.xlsx
└── ternary/<SYSTEM>/
    ├── unscreened/                  the compiled pool, before consistency screening
    │   ├── master_dataset.csv
    │   ├── low_temperature_train.csv
    │   └── high_temperature_test.csv
    └── screened/                    the same pool after Robust-TV
        ├── master_dataset.csv
        ├── low_temperature_train.csv
        └── high_temperature_test.csv
```

`<SYSTEM>` is one of `KCl_NaCl_H2O`, `KCl_MgCl2_H2O`, `MgCl2_MgSO4_H2O`.

| File | Contents |
|---|---|
| `master_dataset.csv` | Every record, with the screening verdict and the numeric evidence behind it. Nothing is deleted; this is the audit trail. |
| `low_temperature_train.csv` | Retained records below the split temperature — the fitting pool. |
| `high_temperature_test.csv` | Retained records above the split temperature — the frozen test set. |

## Key columns

| Column | Meaning |
|---|---|
| `row_id` | `<SYSTEM>::<index>`, stable across every file and every result table |
| `temperature_C` | Temperature, °C |
| `solute_1_wt_pct` | Liquid-phase mass fraction of the input salt, wt% |
| `solute_2_wt_pct` | Liquid-phase mass fraction of the target salt, wt% |
| `solid_phase_standardized` | Coexisting solid phase as reported in the source, standardised. **Never read by the screener**; used only for post-hoc verification and for the Pitzer candidate set |
| `source_handbook_id` | Stable key of the handbook the record was transcribed from |
| `source_handbook` | Full bibliographic reference of that handbook |
| `verified_printed_page` | Printed page in that handbook |
| `verified_source_reference` | The primary study the handbook itself cites for the record |
| `protocol_split` | `train` or `test`, by the system's split temperature |
| `rtv_residual_wt_pct` | Robust-TV residual of the record against the fitted surface |
| `rtv_threshold_wt_pct` | System-specific threshold τ applied to that residual |
| `cleaning_status` | `kept` or the exclusion verdict |
| `cleaning_rule`, `cleaning_reason` | Which rule fired and why |

Columns prefixed `rmts_` come from an earlier screening criterion that is not
reported in the manuscript. They are retained in the released tables because they
were present when the pool was frozen, and removing them would change files whose
digests are recorded in the run records.

## Binary saturation curves

| File | Points | Temperature range |
|---|---|---|
| `NaCl_H2O.xlsx` | 51 | −22.0 to 220.0 °C |
| `KCl_H2O.xlsx` | 13 | −40.0 to 200.0 °C |
| `MgCl2_H2O.xlsx` | 24 | −33.6 to 200.0 °C |
| `MgSO4_H2O.xlsx` | 123 | −3.9 to 238.0 °C |

These curves define `w1,sat(T)` and `w2,sat(T)`, the endpoints BARC anchors to,
and they are also the source from which the Pitzer single-salt `ln K(T)` curves
are back-calculated.

## Not redistributed here

The PHREEQC thermodynamic database `pitzer.dat` is required by the Pitzer
benchmark but is not included; it is distributed with PHREEQC 3.9.0 by the
U.S. Geological Survey. Only the binary `-B0`, `-B1`, `-B2` and `-C0` blocks are
read.
