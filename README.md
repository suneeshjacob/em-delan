[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25072208.svg)](https://doi.org/10.5281/zenodo.25072208)

# EM-DeLaN: electromechanical deep Lagrangian networks for voltage-driven manipulators

Code, data and results for the paper

> A. S. Jacob, A. Chakraborty, O. G. Murugan, A. K, "Electromechanical deep Lagrangian networks for voltage-driven
> manipulators with unknown transmissions: identification from motor voltages and encoders, time-scale analysis and
> applications", submitted to *Mechatronics*, 2026.

EM-DeLaN identifies a voltage-driven manipulator (DC motors, unknown transmissions, no current sensors) from motor
voltages and encoder readings, without current labels in training. The mechanical dynamics are a deep Lagrangian network, the windings follow the
DC-motor equations, and the gearbox efficiencies are relative torque gains. The current implied by the learned inverse
dynamics replaces the measured current in an integral form of the winding equation.

All models are written in plain NumPy with a small reverse-mode automatic-differentiation module (`ad.py`);
no deep-learning framework or GPU is needed.

## Contents

| Folder | What it holds |
|---|---|
| `simulation/` | Simulated 2R/3R arms, EM-DeLaN / QS-DeLaN / black-box models, experiments, applications and analysis scripts (Sections 3-7 of the paper) |
| `sweep/` | Back-EMF / viscous-friction sweep (Section 6.4, Table 6) and the batch script used on the HPC |
| `hardware/probe/` | Data collection on the SO-101 follower arm (Feetech STS3215 servos): scan, stall test, excitation runs |
| `hardware/identification/` | Identification on the SO-101 recordings (Section 8): data pipeline, training, evaluation, summary and figure |
| `hardware/data/` | SO-101 recordings: excitation runs 1-3, cold/warm repetitions, warm-up, stall tests |
| `review_round4/` | Loss-scaling test of the gain bias, long and causal rollouts, history-based baseline (Sections 6.2 and 6.6) |
| `hardware/identification/round5/` | SO-101 comparisons with QS-DeLaN with a learnable voltage filter and with history-based networks (Section 8.3) |
| `simulation/equivalence_check.py` | Numerical check of the equivalence transformations of Proposition 3 (Supplementary file S1, Section S7) |
| `results/` | Per-seed results (JSON) behind all tables of the paper and of Supplementary file S1 |

## Requirements

Python 3.10 or later with NumPy, SciPy and Matplotlib. Data collection additionally needs `scservo_sdk`
(Feetech SDK, installed with LeRobot) and a serial connection to the servo bus.

## Reproducing the results

**Hardware identification (Section 8).** From `hardware/identification/`:

    python so101_ident.py ../data OUT 3000 1            # all variants, seed 1 (about 1 h on one core)
    python so101_ident.py ../data OUT 3000 1 EMd,QSd    # only the data-sheet variants
    python so101_summary.py OUT 3000                    # tables (mean +- sd over the seeds found in OUT)
    python so101_figure.py OUT 1 3000                   # Figure 8

Variants: `EM`, `QS` (back-EMF constants learned), `EMd`, `QSd` (data sheet), `EMk`, `QSk` (calibrated on runs 1-2),
`BB` (black box). Set `EXTRA_TEST=cold_s1,warm_s1` to also evaluate on the repetitions.

**Back-EMF / friction sweep (Section 6.4).** `python sweep/ke_friction_sweep.py simulation OUT 3000 16`
(60 runs; 16 parallel workers).

**Simulations (Sections 5-7).** See `simulation/README.md`.

**Review experiments (round 4).** `python review_round4/round4.py simulation OUT all 16`.

**Hardware comparisons (round 5).** From `hardware/identification/round5/` (with `ad.py`, `nets.py`, `emrhpn.py` and
`so101_ident.py` from `hardware/identification/` beside `round5.py`):

    python round5.py ../../data OUT 1 EMd,QSd,QSFd,H5,H10 3000   # seed 1
    python summarize5.py OUT 3000

`QSFd`, `QSFk`: QS-DeLaN with a learnable first-order filter on the voltage; `H5`, `H10`: history-based networks
(9.2 ms and 36.8 ms of history). Results of 10 seeds: `results/hardware/round5/`.

**Equivalence check (Supplementary file S1, Section S7).** `python simulation/equivalence_check.py`.

## SO-101 data format

Each `excite_*.npz`, `cold_s1.npz`, `warm_s1.npz` and `warmup.npz` holds, for joints 1-6 (columns):

| Key | Meaning | Unit |
|---|---|---|
| `t` | time stamp of each sample | s |
| `goal` | goal position sent to the servo | counts (4096 per output revolution) |
| `pos` | present position | counts |
| `speed` | present speed (register 58) | counts/s |
| `duty_signed_raw` | PWM duty cycle, positive towards increasing position | 0.1 % |
| `volt_raw` | supply voltage | 0.1 V |
| `cur_raw` | supply current (= abs(duty) x winding current) | 6.5 mA |
| `temp` | reported temperature (discard isolated values above 80) | deg C |

plus the goal parameters (`P0`, `A`, `lo`, `hi`, `ids`) and a `*_meta.json` file per run. Stall files
(`stall_*.npy`) have the columns: duty cap (%), direction, motion (counts), speed, duty, supply voltage (V),
supply current (A), temperature (deg C).

Effective resistances of the servos from the cold stall tests (joints 1-5): 3.60, 3.75, 3.59, 3.91, 3.71 ohm
(the specification gives a motor terminal resistance of 1.0 ohm; the effective values include the driver).
The manufacturer's memory table calls register 69 the phase current; the stall data, which grow with the square of
the duty cycle, are consistent with a supply current, and the register is treated as such.

## Safety note for the probe

The probe refuses to enable torque when a joint is outside its stored position limits, ramps the motion in and out,
and limits torque to 60 %. Clear the workspace and keep a hand on the power switch during excitation runs.

## Licence

Code: MIT licence (`LICENSE`). Data and results: CC BY 4.0 (`LICENSE-data`).

## Citation

See `CITATION.cff`. Code and data (all versions): https://doi.org/10.5281/zenodo.25072208. Please also cite the paper once published.

## Contact

Akkarapakam Suneesh Jacob, Vellore Institute of Technology, Chennai, India (suneesh.jacob@vit.ac.in)