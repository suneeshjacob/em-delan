"""Example rollout (2R coupled, seed 1), configuration V: EM-DeLaN (rules c and b), QS-DeLaN, black box."""
import os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from plant import SYSTEMS
from exp import test_sets, anchors
from emrhpn import Data, EMModel, BlackBox, train
from applications import get_models

OUT = sys.argv[1] if len(sys.argv) > 1 else "em_paper"
os.makedirs(os.path.join(OUT, "figures"), exist_ok=True)
C1, C2, C3, C4, INK, INK2, GRID = "#2a78d6", "#eb6834", "#1baf7a", "#8a5cd6", "#0b0b0b", "#52514e", "#d9d8d4"
plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5, "legend.frameon": False,
                     "legend.fontsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7, "pdf.fonttype": 42})
seed, sysn, tr = 1, "2R", "coupled"
mods = get_models(sysn, tr, seed)
plant, data = mods["plant"], mods["data"]
rng = np.random.default_rng([seed, 3]); m = plant.mot
fac = lambda: np.exp(rng.uniform(-np.log(2), np.log(2), plant.n))
el = dict(R=m.R * fac(), L=m.L * fac(), Ke=m.Ke * fac())
Rm = m.R * (1 + 0.01 * rng.standard_normal(plant.n))
Rf, gf = anchors(plant, "V", "comp", True)
comp = EMModel(np.random.default_rng([seed, 3]), data, "delan", "V", 64, el, Rm, Rf, gf, freq_init_scale=0.5)
train(comp, data, np.random.default_rng([seed, 11]), iters=3000)
bb = BlackBox(np.random.default_rng([seed, 3]), data, "V", 64)
train(bb, data, np.random.default_rng([seed, 11]), iters=12000)
models = {"V-all": mods["em"], "V-comp": comp, "QS": mods["qs"], "BB": bb}

d = test_sets(sysn, tr)["id"]
ev = Data(d, data.mu, data.s, measured=False, w=5)
traj, start, H, nsub = 0, 2000, 200, 4
h = d["Ts"] / nsub
t = np.arange(1, H + 1) * d["Ts"] * 1e3
truth_i = d["i"][traj, start + 1:start + H + 1]
truth_xd = ev.XD[traj, start + 1:start + H + 1]
n = plant.n
preds = {}
for name, mod in models.items():
    x0, xd0, xdd0 = ev.X[traj, start][None], ev.XD[traj, start][None], ev.XDD[traj, start][None]
    if name == "BB":
        z = np.concatenate([x0, xd0], 1)
    elif name == "QS":
        e = mod.el(); v0 = d["v"][traj, start][None]
        z = np.concatenate([x0, xd0, (v0 - e["Ke"] * mod.s * xd0) / e["R"]], 1)
    else:
        z = np.concatenate([x0, xd0, mod.init_current(x0, xd0, xdd0, None)], 1)
    P = []
    for k in range(H):
        v = d["v"][traj, start + k][None]
        for _ in range(nsub):
            z = mod.step(z, v, h)
        P.append(z[0].copy())
    preds[name] = np.array(P)
fig, axs = plt.subplots(2, 2, figsize=(7.0, 3.5), sharex=True)
for j in range(n):
    axs[0, j].plot(t, truth_i[:, j], color=INK, lw=1.6, label="true current (never measured)")
    axs[0, j].plot(t, preds["V-all"][:, 2 * n + j], color=C1, lw=1.1, label="EM-DeLaN, all $R_k$ measured")
    axs[0, j].plot(t, preds["V-comp"][:, 2 * n + j], color=C4, lw=1.0, ls="-.", label="EM-DeLaN, $R_1$ only, $\\gamma=1$")
    axs[0, j].plot(t, preds["QS"][:, 2 * n + j], color=C2, lw=1.0, ls="--", label="QS-DeLaN")
    axs[1, j].plot(t, truth_xd[:, j], color=INK, lw=1.6, label="true")
    axs[1, j].plot(t, preds["V-all"][:, n + j], color=C1, lw=1.1, label="EM-DeLaN")
    axs[1, j].plot(t, preds["QS"][:, n + j], color=C2, lw=1.0, ls="--", label="QS-DeLaN")
    axs[1, j].plot(t, preds["BB"][:, n + j], color=C3, lw=1.1, ls=":", label="black box (V)")
    axs[0, j].set_title(f"motor {j + 1}", fontsize=8, color=INK)
    axs[1, j].set_xlabel("rollout time (ms)")
axs[0, 0].set_ylabel("current (A)"); axs[1, 0].set_ylabel("normalised velocity $\\dot x$ (1/s)")
h1, l1 = axs[0, 0].get_legend_handles_labels(); h2, l2 = axs[1, 0].get_legend_handles_labels()
fig.legend(h1 + h2[3:], l1 + l2[3:], loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.0))
fig.tight_layout(rect=(0, 0, 1, 0.88))
fig.savefig(os.path.join(OUT, "figures", "example.pdf"))
print("saved; R comp", comp.el()["R"] / m.R, "Ke comp", comp.el()["Ke"] / m.Ke)
