# Round 5 (second pre-submission review)

Software-only comparisons on the existing SO-101 recordings (runs 1-2 train, run 3 test, as in the paper).

| Name | Model |
|---|---|
| EMd, QSd / EMk, QSk | EM-DeLaN and QS-DeLaN, back-EMF constants from the data sheet (d) or the calibration (k), re-run with this code |
| QSFd, QSFk | QS-DeLaN with a learnable first-order filter on the input voltage, tau_v in (0, 40 ms) per joint (E2) |
| H5, H10 | history-based network: 5 past samples at 1.84 ms (9.2 ms) and 10 past samples at 3.7 ms (36.8 ms) (E3) |

Both history settings are reported; nothing is selected on the test run. Other settings are those of so101_ident.py.
Output: results/round5_summary.txt (mean +- SD over 10 seeds; velocity nRMSE over 0.2 s and 1 s, supply-current
nRMSE and correlation over 1 s, learned tau_v) and one JSON per seed and job.
