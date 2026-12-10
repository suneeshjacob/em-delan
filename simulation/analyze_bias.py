"""Summary of the 3R gain-bias study (python hpc_jobs.py bias) -> bias_summary.md and bias_summary.json.

For each variant and sensing configuration:
  yaw-pitch scale error  = (gamma_2/gamma_1) / (eta_2/eta_1) - 1   (across the weak centrifugal coupling)
  pitch-pair ratio error = (gamma_3/gamma_2) / (eta_3/eta_2) - 1   (within the strongly coupled pitch pair)
These ratios do not depend on which joint is the anchor. 'oraclegain' fixes the gains at the true values:
if the learned gains reach a LOWER training loss than the true gains, the bias is a property of the
objective/model class (more training cannot remove it); if HIGHER, training has not converged.
"""
import os, glob, json
import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
VARIANT_KEYS = ("iters", "size", "anchor_joint", "n_train", "gam_oracle")
BIAS_SEEDS = set(range(1, int(os.environ.get("BIAS_MAX_SEED", "10")) + 1))   # same seeds for every variant


def variant(c):
    if c.get("gam_oracle"):
        return "oraclegain"
    if c.get("iters") == 30000 and c.get("size") == 192 and c.get("n_train") == 12:
        return "combined"
    if c.get("iters") == 30000:
        return "iters30k"
    if c.get("iters") == 10000:
        return "iters10k"
    if c.get("size") == 192:
        return "width192"
    if c.get("anchor_joint") == 1:
        return "pitchanchor"
    if c.get("n_train") == 12:
        return "data12"
    if c.get("iters") == 3000:
        return "base"
    return None


def ratios(r):
    g, t = np.array(r["el_est"]["gam"]), np.array(r["el_true"]["gam"])
    return 100 * ((g[1] / g[0]) / (t[1] / t[0]) - 1), 100 * ((g[2] / g[1]) / (t[2] / t[1]) - 1)


rows = {}
for f in glob.glob(os.path.join(ROOT, "results", "3R_coupled_EM-DeLaN_*.json")):
    r = json.load(open(f)); c = r["cfg"]
    if c["anchor"] != "all" or not c["relgain"] or c["q_abs"] != 5e-4 or c["tau_e_ms"] != 2.0 \
            or c.get("pointwise") or c.get("sg_w", 5) != 5 or "train_kw" in c or c.get("exact") or c.get("h_I", 10) != 10:
        continue
    v = variant(c)
    if v is None or c["seed"] not in BIAS_SEEDS:
        continue
    sc, pr = ratios(r)
    rows.setdefault((v, c["sensing"]), {})[c["seed"]] = dict(
        scale=sc, pitch=pr, gam=r["el_est"]["gam"], M=100 * r["mech"]["M_err"], loss=r.get("final_loss"),
        xd=r["roll_id"]["nrmse_xd"], i=r["roll_id"]["nrmse_i"], t=r["train_time"])

ORDER = ["base", "iters10k", "iters30k", "width192", "pitchanchor", "data12", "combined", "oraclegain"]
out = {"variants": {}, "oracle_vs_learned": {}}
lines = ["# 3R gain-bias study", "",
         "Mean (sd) over seeds. Scale error: yaw vs pitch gain ratio; pitch error: gamma3/gamma2 ratio (both %).", "",
         "| variant | config | n | scale error | pitch-pair error | inertia error | velocity nRMSE | current nRMSE | train time (min) |",
         "|---|---|---|---|---|---|---|---|---|"]
f = lambda v: f"{np.mean(v):.1f} ({np.std(v, ddof=1) if len(v) > 1 else 0:.1f})"
for se in ("I", "V"):
    for v in ORDER:
        d = rows.get((v, se))
        if not d:
            continue
        S = sorted(d)
        col = lambda k: [d[s][k] for s in S]
        lines.append(f"| {v} | {se} | {len(S)} | {f(col('scale'))} | {f(col('pitch'))} | {f(col('M'))} | "
                     f"{f(col('xd'))} | {f(col('i'))} | {np.mean(col('t')) / 60:.0f} |")
        out["variants"][f"{v}_{se}"] = {"seeds": S, **{k: [round(x, 4) if isinstance(x, float) else x for x in col(k)]
                                                        for k in ("scale", "pitch", "M", "xd", "i", "loss", "gam")}}
lines += ["", "## Training loss: learned gains minus true (oracle) gains, same seed and data", "",
          "Negative = the learned (biased) gains fit the training objective better than the true gains.", "",
          "| config | n | mean difference | per seed |", "|---|---|---|---|"]
for se in ("I", "V"):
    a, b = rows.get(("base", se), {}), rows.get(("oraclegain", se), {})
    S = [s for s in sorted(set(a) & set(b)) if a[s]["loss"] is not None and b[s]["loss"] is not None]
    if S:
        dl = [a[s]["loss"] - b[s]["loss"] for s in S]
        rel = [100 * (a[s]["loss"] - b[s]["loss"]) / b[s]["loss"] for s in S]
        lines.append(f"| {se} | {len(S)} | {np.mean(dl):.4g} ({np.mean(rel):+.2f} %) | "
                     + ", ".join(f"{x:+.2f}%" for x in rel) + " |")
        out["oracle_vs_learned"][se] = dict(seeds=S, diff=dl, rel_percent=rel)
diag = {}
for f_ in glob.glob(os.path.join(ROOT, "results_diag", "*.json")):
    r = json.load(open(f_)); diag[os.path.basename(f_).split("3R")[0]] = dict(gam=r["el_est"]["gam"], seed=r["cfg"]["seed"])
if diag:
    lines += ["", "## Diagnostics (seed 1, configuration I)", ""] + [f"* {k}: gammas {np.round(v['gam'], 3).tolist()}" for k, v in diag.items()]
    out["diag"] = diag
open(os.path.join(ROOT, "bias_summary.md"), "w").write("\n".join(lines) + "\n")
json.dump(out, open(os.path.join(ROOT, "bias_summary.json"), "w"), indent=1, default=float)
print("\n".join(lines))

# LaTeX rows for the paper (em_paper/tables/bias.tex)
LAB = {"base": "Default (3000 iterations, width 96, 6 trajectories)", "iters10k": "10{,}000 iterations",
       "iters30k": "30{,}000 iterations$^{*}$", "width192": "Hidden width 192", "pitchanchor": "Anchor at pitch joint 2",
       "data12": "12 training trajectories", "combined": "30{,}000 it., width 192, 12 traj.$^{*}$",
       "oraclegain": "Gains fixed at true values"}
tex = []
for v in ORDER:
    cells = [LAB[v]]
    for se in ("I", "V"):
        d = rows.get((v, se), {})
        S = sorted(d)
        if not S:
            cells += ["--"] * 4; continue
        m = lambda k: np.mean([d[s][k] for s in S])
        sdv = lambda k: np.std([d[s][k] for s in S], ddof=1) if len(S) > 1 else 0.0
        if v == "oraclegain":
            cells += ["(0)", "(0)"]
        else:
            cells += [f"{m('scale'):+.1f}$\\pm${sdv('scale'):.1f}", f"{m('pitch'):+.1f}$\\pm${sdv('pitch'):.1f}"]
        cells += [f"{m('M'):.1f}", f"{m('xd'):.2f}"]
    tex.append(" & ".join(cells) + r" \\")
os.makedirs(os.path.join(ROOT, "em_paper", "tables"), exist_ok=True)
open(os.path.join(ROOT, "em_paper", "tables", "bias.tex"), "w").write("\n".join(tex) + "\n")
