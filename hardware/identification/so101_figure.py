"""Figure: measured vs predicted supply current (and velocity) on the first test segment of run s3,
open-loop 1 s windows driven by the logged voltage. Usage: python so101_figure.py OUT_DIR [seed] [iters]"""
import json, os, sys, glob
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = sys.argv[1]
SEED = sys.argv[2] if len(sys.argv) > 2 else "1"
IT = sys.argv[3] if len(sys.argv) > 3 else "3000"


def load(kind):
    for fn in (f"{OUT}/traces_s{SEED}_it{IT}_{kind}.json", f"{OUT}/traces_s{SEED}_{kind}.json"):
        if os.path.exists(fn):
            return json.load(open(fn))
    raise FileNotFoundError(kind)


MODELS = [("EM", "Ke learned", "#257de0", "-"), ("EMd", "Ke from datasheet", "#f47230", "--"),
          ("EMk", "Ke calibrated", "#00b894", "-.")]
JOINTS = [1, 2]            # zero-based: joints 2 and 3 (gravity loaded) ...
JOINTS = [0, 1, 2]         # joints 1, 2, 3
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#8a8a8a", "axes.linewidth": 0.6, "xtick.color": "#555555",
                     "ytick.color": "#555555", "axes.labelcolor": "#222222"})
fig, axes = plt.subplots(len(JOINTS), 1, figsize=(7.0, 1.55 * len(JOINTS) + 0.5), sharex=True)
ref = load("EMk")
t = np.array(ref["t"]); meas = np.array(ref["isup_meas"])
order = np.argsort(t[:, 0])
for a, j in zip(axes, JOINTS):
    for w in order:
        a.plot(t[w], 1e3 * meas[w, :, j], color="#222222", lw=1.0, label="measured" if w == order[0] else None)
    for kind, lab, col, ls in MODELS:
        tr = load(kind)
        P = np.array(tr["isup_pred"])
        for w in order:
            a.plot(t[w], 1e3 * P[w, :, j], color=col, lw=1.2, ls=ls, label=lab if w == order[0] else None)
    for w in order[1:]:
        a.axvline(t[w, 0], color="#d0d0d0", lw=0.5, zorder=0)
    a.set_ylabel(f"joint {j + 1}\nsupply current (mA)")
    a.grid(axis="y", color="#ececec", lw=0.5)
axes[-1].set_xlabel("time in test segment (s); each 1 s window is an open-loop rollout from the measured state")
axes[0].legend(ncol=4, frameon=False, loc="lower left", bbox_to_anchor=(0, 1.0))
fig.tight_layout()
for ext in ("pdf", "png"):
    fig.savefig(f"{OUT}/so101_current.{ext}", dpi=200)
print("saved", f"{OUT}/so101_current.pdf")
