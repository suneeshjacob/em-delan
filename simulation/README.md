# Simulation study (Sections 3-7 of the paper)

Plain NumPy/SciPy; no GPU. Every run writes one JSON file to `results/` and is skipped if that file exists.

| File | Purpose |
|---|---|
| `ad.py` | reverse-mode automatic differentiation and Adam |
| `rigid.py`, `plant.py` | rigid-body arms (2R, 3R), DC motors, geared and coupled transmissions, data generation |
| `nets.py` | deep Lagrangian network (and other mechanical models) |
| `emrhpn.py` | EM-DeLaN / QS-DeLaN / black box: data windows, losses, training, rollouts, metrics |
| `exp.py` | one identification run (`exp.run(system, transmission, method, sensing, seed, ...)`) |
| `applications.py` | voltage feedforward, momentum-observer collision detection, online resistance tracking |
| `excitation.py` | excitation design with the weak-coupling sensitivity criterion |
| `diag_gain.py` | diagnostics of the 3R gain bias |
| `example_em.py` | worked example and figures |
| `hpc_jobs.py`, `run_hpc.sh` | task lists and parallel runner (`NWORK` processes) |
| `analyze_em.py`, `analyze_bias.py`, `analyze_round2.py` | tables, figures and summaries from `results/` |
| `tests.py` | gradient and derivative checks |

Quick check (a few minutes):

    python tests.py
    bash run_hpc.sh check

Full reproduction (on 16 cores: about 2 h for `repro`, 3-4 h each for `bias` and `seeds`, plus `round2`):

    bash run_hpc.sh repro      # main tables and figures, seeds 1-5   -> em_paper/tables, em_paper/figures
    bash run_hpc.sh seeds      # seeds 6-20                            -> analysis_seeds/
    bash run_hpc.sh bias       # 3R gain-bias study                    -> bias_summary.md
    bash run_hpc.sh round2     # signal-processing test and 10,000-iteration benchmark -> round2_summary.md

The per-seed results used in the paper are in `../results/simulation/`.
The back-EMF / friction sweep is in `../sweep/` (run it with this folder as CODE_DIR).
