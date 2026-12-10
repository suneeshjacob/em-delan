# EM-DeLaN round 4 (response to the pre-submission review)

A. 3R coupled arm, configuration I, EM-DeLaN: torque-domain vs current-domain mechanical residual,
   3000 and 10,000 iterations, seeds 1-10 (40 runs). Tests whether the gain bias comes from the d^2 scaling of the loss.
B. Rollouts over 0.2 s, 1 s and the whole 5-s test trajectories, with centred (paper) and causal (one-sided filter
   on noisy encoder samples) initialisation; 2R/3R x gear/coupled, configuration V, seeds 1-5.
C. A history-based neural baseline (NARX: last 10 samples of velocity and voltage) next to EM-DeLaN, QS-DeLaN
   and the black box in the same runs (80 runs in total for B/C).

Uses the benchmark code in /root/work/em_delan; writes only into round4/.
