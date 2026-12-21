"""Summary of round 5: mean +- SD over seeds of the per-joint-averaged errors on the test run (run 3)."""
import sys, glob, json
import numpy as np
R = {}
IT = sys.argv[2] if len(sys.argv) > 2 else "3000"
SEEDV = {}
for f in sorted(glob.glob(f"{sys.argv[1]}/round5_s*_it{IT}_*.json")):
    d = json.load(open(f))
    for k, v in d.items():
        if k != "config":
            R.setdefault(k, []).append(v); SEEDV.setdefault(k, {})[d["config"]["seed"]] = np.mean(v["long"]["nrmse_xd"])
order = ["EMd", "QSd", "QSFd", "EMk", "QSk", "QSFk", "H5", "H10"]
ms = lambda a: f"{np.mean(a):6.1f} +- {np.std(a, ddof=1) if len(a) > 1 else 0:4.1f}"
print(f"{'model':6s} {'seeds':>5s} {'params':>7s} {'vel 0.2 s %':>15s} {'vel 1 s %':>15s} {'cur 1 s nRMSE %':>16s} {'corr':>5s} {'div':>5s}  tau_v (ms, per joint)")
for k in order:
    if k not in R: continue
    rs = R[k]
    v2 = [np.mean(r["short"]["nrmse_xd"]) for r in rs]; v1 = [np.mean(r["long"]["nrmse_xd"]) for r in rs]
    cur = [np.mean(r["long"]["nrmse_isup"]) for r in rs] if "nrmse_isup" in rs[0]["long"] else None
    cor = [np.mean(r["long"]["corr_isup"]) for r in rs] if cur else None
    dv = max(r["long"]["diverged"] for r in rs)
    tv = np.mean([r["tau_v_ms"] for r in rs], 0).round(1).tolist() if "tau_v_ms" in rs[0] else ""
    print(f"{k:6s} {len(rs):5d} {rs[0]['nparams']:7d} {ms(v2):>15s} {ms(v1):>15s} {ms(cur) if cur else '--':>16s} "
          f"{np.mean(cor) if cor else float('nan'):5.2f} {dv:5.3f}  {tv}")
# paired differences of the 1-s velocity error over common seeds
for ref, oth in [("EMd", "QSFd"), ("EMd", "QSd"), ("EMk", "QSFk"), ("EMd", "H5"), ("EMd", "H10")]:
    if ref in SEEDV and oth in SEEDV:
        c = sorted(set(SEEDV[ref]) & set(SEEDV[oth]))
        d = np.array([SEEDV[oth][i] - SEEDV[ref][i] for i in c])
        print(f"1-s velocity, {oth} - {ref}: {d.mean():+.2f} +- {d.std(ddof=1) if len(d) > 1 else 0:.2f} points over {len(d)} seeds")
