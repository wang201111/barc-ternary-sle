# Data availability

## What is in this repository

| Path | Contents | Rows |
|---|---|---|
| `data/binary/NaCl_H2O.xlsx` | NaCl–H₂O saturation curve, −22 to 220 °C | 51 |
| `data/binary/KCl_H2O.xlsx` | KCl–H₂O saturation curve, −40 to 200 °C | 13 |
| `data/binary/MgCl2_H2O.xlsx` | MgCl₂–H₂O saturation curve, −33.6 to 200 °C | 24 |
| `data/binary/MgSO4_H2O.xlsx` | MgSO₄–H₂O saturation curve, −3.9 to 238 °C | 123 |
| `data/ternary/KCl_NaCl_H2O/` | compiled ternary pool, unscreened and screened | 807 |
| `data/ternary/KCl_MgCl2_H2O/` | compiled ternary pool, unscreened and screened | 557 |
| `data/ternary/MgCl2_MgSO4_H2O/` | compiled ternary pool, unscreened and screened | 973 |

Each ternary system directory contains three files under both `unscreened/` and
`screened/`:

```
master_dataset.csv          every record, with the screening verdict and the
                            numeric evidence behind it; nothing is deleted
low_temperature_train.csv   the fitting pool below the split temperature
high_temperature_test.csv   the frozen test rows above it
```

Required columns: `temperature_C`, `solute_1_wt_pct`, `solute_2_wt_pct`,
`verified_source_reference` and, where the original publication reported one,
`solid_phase_standardized`. The screener never reads `solid_phase_standardized`;
that column is used only for post-hoc verification and to build the Pitzer
candidate-phase set.

`master_dataset.csv` is the audit trail: any question of the form "why is this
record not in the training set" is answered by one lookup, through
`cleaning_status`, `cleaning_rule` and `cleaning_reason`.

## Provenance

Ternary solid–liquid equilibrium records are transcribed from four published
solubility handbooks. Every record carries the handbook it came from in
`source_handbook_id`, its full bibliographic reference in `source_handbook`, the
printed page in `verified_printed_page`, and the primary study that the handbook
itself cites in `verified_source_reference`, so that any individual value can be
traced back to the original publication.

| `source_handbook_id` | Handbook | Records |
|---|---|---|
| `zdanovsky1953_v1` | Zdanovskii AB, Liakhovskaia EI, Shleimovich RE, et al. *Spravochnik eksperimental'nykh dannykh po rastvorimosti mnogokomponentnykh vodno-solevykh sistem*. Vol. 1: Ternary systems. Leningrad–Moscow: Goskhimizdat; 1953. Russian. | 1195 |
| `pelsh1973_v1b2` | Pel'sh AD, editor. *Spravochnik eksperimental'nykh dannykh po rastvorimosti mnogokomponentnykh vodno-solevykh sistem*. 2nd ed. Vol. 1: Ternary systems, Book 2. Leningrad: Khimiya; 1973. Russian. | 813 |
| `linke1965_v2` | Linke WF. *Solubilities: Inorganic and Metal-Organic Compounds*. 4th ed. Vol. 2: K–Z. Washington (DC): American Chemical Society; 1965. | 305 |
| `seidell1919_2ed` | Seidell A. *Solubilities of Inorganic and Organic Compounds*. 2nd ed. New York: D. Van Nostrand; 1919. | 24 |

Binary saturation curves for NaCl–H₂O, KCl–H₂O, MgCl₂–H₂O and MgSO₄–H₂O derive
from the same handbooks and from the wide-temperature compilations cited in the
manuscript. `data/README.md` gives the per-system breakdown and the meaning of
every column.

## Not redistributed here

The PHREEQC thermodynamic database `pitzer.dat` is required by the Pitzer
benchmark but is not included. It is distributed with PHREEQC 3.9.0 by the
U.S. Geological Survey. Only the binary `-B0`, `-B1`, `-B2` and `-C0` blocks are
read; `-THETA`, `-PSI`, `-LAMBDA` and `-ZETA` are refused by the parser so that
the ternary mixing parameters remain an output of the fit rather than an input.
Every binary parameter that enters the model is echoed with its verbatim source
line into `results/pitzer/binary_parameter_provenance.csv`.

## Redistribution

Ternary records are transcribed from published sources; redistribution terms
follow those sources. The compiled tables are released here as the derived
dataset supporting the manuscript, with the source of every record recorded, so
that any individual value can be traced back to its original publication.
