"""Diagnostic for the 3R yaw-pitch gain bias (configuration I): matched Coulomb width, or noise-free signals."""
import os, sys, json
import numpy as np
import exp, plant as P
kind, seed = sys.argv[1], int(sys.argv[2])
if kind == "coul":
    exp.CACHE = os.path.join(exp.ROOT, "cache_diag"); exp.RESULTS = os.path.join(exp.ROOT, "results_diag")
    os.makedirs(exp.CACHE, exist_ok=True); os.makedirs(exp.RESULTS, exist_ok=True)
    orig = P.SYSTEMS["3R"]
    def patched(trans, tau_e_ms=2.0):
        p = orig(trans, tau_e_ms); p.mot.coul_w = 1.0; return p
    P.SYSTEMS["3R"] = patched; exp.SYSTEMS["3R"] = patched
    r = exp.run("3R", "coupled", "EM-DeLaN", "I", seed, ood=False, tag="diagcoul_")
else:
    exp.RESULTS = os.path.join(exp.ROOT, "results_diag"); os.makedirs(exp.RESULTS, exist_ok=True)
    r = exp.run("3R", "coupled", "EM-DeLaN", "I", seed, ood=False, q_abs=1e-9, i_rel=1e-9, tag="diagnoise_")
g = r["el_est"]["gam"]
print(kind, seed, "gam", [round(x, 3) for x in g], "true", [round(x, 3) for x in r["el_true"]["gam"]], "M", round(r["mech"]["M_err"], 3), "xd", round(r["roll_id"]["nrmse_xd"], 2))
