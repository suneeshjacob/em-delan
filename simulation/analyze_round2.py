"""Round 2 summary -> round2_summary.md, round2_summary.json, em_paper/tables/bias2.tex, em_paper/tables/iters.tex

(1) Signal-processing test of the 3R gain bias (seeds 1-10, 3R coupled, EM-DeLaN):
    default, exact signals, exact signals with true gains, noise removed, filter 7/21 samples, window 5/20.
    If the bias vanishes with exact signals (and the true gains then give the lower training loss), the
    bias is caused by noise/filtering/windowing; if it remains, its source is the model class or objective.
(2) Training length: 3000 vs 10,000 iterations for EM-DeLaN and QS-DeLaN in all cases (seeds 1-20).
"""
import os, glob, json
import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
TAB = os.path.join(ROOT, "em_paper", "tables"); os.makedirs(TAB, exist_ok=True)
OTHER = ("size", "anchor_joint", "n_train", "train_kw")


def load(pattern):
    for f in glob.glob(os.path.join(ROOT, "results", pattern)):
        r = json.load(open(f)); c = r["cfg"]
        if c["seed"] == 0 or c["anchor"] != "all" or not c["relgain"] or c["tau_e_ms"] != 2.0 \
                or c.get("pointwise") or any(k in c for k in OTHER):
            continue
        yield r, c


def mstd(v, f="{:.1f}"):
    v = np.asarray([x for x in v if x is not None], float)
    if len(v) == 0:
        return "--"
    return (f + r"$\pm$" + f).format(v.mean(), v.std(ddof=1) if len(v) > 1 else 0.0)


out, md = {}, ["# Round 2 results", ""]

# ------------------------------------------------------------------ (1) bias attribution
def variant(c):
    if c["iters"] != 3000:
        return None
    noisefree = c["q_abs"] < 1e-6
    if c.get("exact"):
        return "exact_oracle" if c.get("gam_oracle") else "exact"
    if c.get("gam_oracle"):
        return "oraclegain" if (c.get("sg_w", 5) == 5 and c["h_I"] == 10 and not noisefree) else None
    if noisefree:
        return "noisefree" if (c.get("sg_w", 5) == 5 and c["h_I"] == 10) else None
    if c["q_abs"] != 5e-4:
        return None
    if c.get("sg_w", 5) != 5:
        return {3: "sg3", 10: "sg10"}.get(c["sg_w"]) if c["h_I"] == 10 else None
    if c["h_I"] != 10:
        return {5: "h5", 20: "h20"}.get(c["h_I"])
    return "base"


def ratios(r):
    g, t = np.array(r["el_est"]["gam"]), np.array(r["el_true"]["gam"])
    return 100 * ((g[1] / g[0]) / (t[1] / t[0]) - 1), 100 * ((g[2] / g[1]) / (t[2] / t[1]) - 1)


B = {}
for r, c in load("3R_coupled_EM-DeLaN_*.json"):
    v = variant(c)
    if v is None or c["seed"] > 10:
        continue
    sc, pr = ratios(r)
    B.setdefault((v, c["sensing"]), {})[c["seed"]] = dict(scale=sc, pitch=pr, M=100 * r["mech"]["M_err"],
                                                         xd=r["roll_id"]["nrmse_xd"], loss=r.get("final_loss"),
                                                         L=float(np.mean(np.abs(np.array(r["el_est"]["L"]) / np.array(r["el_true"]["L"]) - 1)) * 100))
ORDER = ["base", "noisefree", "sg3", "sg10", "h5", "h20", "exact", "oraclegain", "exact_oracle"]
LAB = {"base": "Default (noise, 11-sample filter, window 10)", "noisefree": "Encoder and current noise removed",
       "sg3": "7-sample derivative filter", "sg10": "21-sample derivative filter", "h5": "Window of 5 samples",
       "h20": "Window of 20 samples", "exact": "Exact signals (no noise, exact derivatives)",
       "oraclegain": "True gains fixed, default signals", "exact_oracle": "True gains fixed, exact signals"}
md += ["## (1) 3R gain bias vs signal processing (seeds 1-10)", "",
       "| variant | config | n | scale error % | pitch-pair error % | inertia error % | velocity nRMSE % |", "|---|---|---|---|---|---|---|"]
tex = []
for v in ORDER:
    cells = [LAB[v]]
    for se in ("I", "V"):
        d = B.get((v, se), {}); S = sorted(d)
        col = lambda k: [d[s][k] for s in S]
        if not S:
            cells += ["--"] * 4; continue
        fixed = v in ("oraclegain", "exact_oracle")
        cells += ["(0)" if fixed else mstd(col("scale")), "(0)" if fixed else mstd(col("pitch")),
                  f"{np.mean(col('M')):.1f}", f"{np.mean(col('xd')):.2f}"]
        md.append(f"| {v} | {se} | {len(S)} | {mstd(col('scale'))} | {mstd(col('pitch'))} | {np.mean(col('M')):.1f} | {np.mean(col('xd')):.2f} |")
        out[f"bias2_{v}_{se}"] = {"seeds": S, **{k: [round(float(x), 4) if x is not None else None for x in col(k)]
                                                 for k in ("scale", "pitch", "M", "xd", "loss", "L")}}
    tex.append(" & ".join(cells).replace("$\\pm$", "$\\pm$") + r" \\")
open(os.path.join(TAB, "bias2.tex"), "w").write("\n".join(tex) + "\n")
md += ["", "Training loss with learned gains minus loss with true gains (relative to the latter; negative = learned gains fit better):", ""]
for learned, oracle in (("base", "oraclegain"), ("exact", "exact_oracle")):
    for se in ("I", "V"):
        a, b = B.get((learned, se), {}), B.get((oracle, se), {})
        S = [s for s in sorted(set(a) & set(b)) if a[s]["loss"] is not None and b[s]["loss"] is not None]
        if not S:
            continue
        rel = [100 * (a[s]["loss"] - b[s]["loss"]) / b[s]["loss"] for s in S]
        md.append(f"* {learned} vs {oracle}, {se}: mean {np.mean(rel):+.2f} %, range {min(rel):+.2f} to {max(rel):+.2f} %, "
                  f"negative in {sum(x < 0 for x in rel)}/{len(rel)} seeds")
        out[f"loss_{learned}_vs_{oracle}_{se}"] = dict(seeds=S, rel=[round(x, 3) for x in rel])

# ------------------------------------------------------------------ (2) training length
md += ["", "## (2) Training length: 3000 vs 10,000 iterations (seeds 1-20)", "",
       "| case | method | config | n | velocity 3k | velocity 10k | current 3k | current 10k | gamma err 3k | gamma err 10k | inertia 3k | inertia 10k |",
       "|---|---|---|---|---|---|---|---|---|---|---|---|"]
T = {}
for r, c in load("*_DeLaN_*.json"):
    pass
for f in glob.glob(os.path.join(ROOT, "results", "*.json")):
    r = json.load(open(f)); c = r["cfg"]
    if c["method"] not in ("EM-DeLaN", "QS-DeLaN") or c["seed"] < 1 or c["seed"] > 20 or c["iters"] not in (3000, 10000):
        continue
    if c["anchor"] != "all" or not c["relgain"] or c["tau_e_ms"] != 2.0 or c["q_abs"] != 5e-4 or c.get("pointwise") \
            or c.get("sg_w", 5) != 5 or c["h_I"] != 10 or any(k in c for k in OTHER + ("gam_oracle", "exact")):
        continue
    n = len(r["el_true"]["gam"]); nonanch = list(range(1, n))
    g = 100 * np.mean(np.abs(np.array(r["el_est"]["gam"])[nonanch] / np.array(r["el_true"]["gam"])[nonanch] - 1))
    T.setdefault((c["system"], c["trans"], c["method"], c["sensing"], c["iters"]), {})[c["seed"]] = dict(
        xd=r["roll_id"]["nrmse_xd"], i=r["roll_id"]["nrmse_i"], gam=g, M=100 * r["mech"]["M_err"],
        Ke=100 * float(np.mean(np.abs(np.array(r["el_est"]["Ke"]) / np.array(r["el_true"]["Ke"]) - 1))))
tex = []
for se in ("I", "V"):
    for m in ("EM-DeLaN", "QS-DeLaN"):
        for sysn in ("2R", "3R"):
            for tr in ("gear", "coupled"):
                a, b = T.get((sysn, tr, m, se, 3000), {}), T.get((sysn, tr, m, se, 10000), {})
                S = sorted(set(a) & set(b))
                if not S:
                    continue
                mean = lambda d, k: float(np.mean([d[s][k] for s in S]))
                dxd = [b[s]["xd"] - a[s]["xd"] for s in S]
                md.append(f"| {sysn} {tr} | {m} | {se} | {len(S)} | {mean(a, 'xd'):.2f} | {mean(b, 'xd'):.2f} | {mean(a, 'i'):.2f} | "
                          f"{mean(b, 'i'):.2f} | {mean(a, 'gam'):.1f} | {mean(b, 'gam'):.1f} | {mean(a, 'M'):.1f} | {mean(b, 'M'):.1f} |")
                out[f"iters_{sysn}_{tr}_{m}_{se}"] = dict(seeds=S, **{f"{k}_{it}": round(mean(d, k), 3)
                                                              for it, d in ((3000, a), (10000, b)) for k in ("xd", "i", "gam", "M", "Ke")},
                                                    dxd=[round(x, 3) for x in dxd],
                                                    better_10k=sum(x < 0 for x in dxd))
                tex.append(f"{se} & {m.replace('-DeLaN', '')} & {sysn} {tr} & {mean(a, 'xd'):.2f} & {mean(b, 'xd'):.2f} & "
                           f"{mean(a, 'i'):.1f} & {mean(b, 'i'):.1f} & {mean(a, 'gam'):.1f} & {mean(b, 'gam'):.1f} & "
                           f"{mean(a, 'M'):.1f} & {mean(b, 'M'):.1f} \\\\")
open(os.path.join(TAB, "iters.tex"), "w").write("\n".join(tex) + "\n")
open(os.path.join(ROOT, "round2_summary.md"), "w").write("\n".join(md) + "\n")
json.dump(out, open(os.path.join(ROOT, "round2_summary.json"), "w"), indent=1)
print("\n".join(md))
