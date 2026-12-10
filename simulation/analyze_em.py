"""EM-DeLaN paper: aggregate results/*.json and app_results/*.json into LaTeX table rows (em_paper/tables),
figures (em_paper/figures) and em_paper/facts.json (numbers quoted in the text)."""
import os, glob, json, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, NullFormatter, LogLocator
from plant import SYSTEMS

ROOT = os.path.dirname(os.path.abspath(__file__))
OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "em_paper")


def _seeds(spec):
    out = set()
    for part in spec.split(","):
        a, _, b = part.partition("-")
        out |= set(range(int(a), int(b or a) + 1))
    return out


SEEDS = _seeds(os.environ.get("EM_SEEDS", "1-5"))   # the paper uses seeds 1-5
TAB, FIG = os.path.join(OUT, "tables"), os.path.join(OUT, "figures")
os.makedirs(TAB, exist_ok=True); os.makedirs(FIG, exist_ok=True)

C1, C2, C3, C4 = "#2a78d6", "#eb6834", "#1baf7a", "#8a5cd6"
INK, INK2, GRID = "#0b0b0b", "#52514e", "#d9d8d4"
plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.labelsize": 8, "legend.fontsize": 7,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.grid": True, "grid.color": GRID,
                     "grid.linewidth": 0.5, "lines.linewidth": 1.4, "lines.markersize": 4.5,
                     "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42,
                     "legend.frameon": False})

DEF = dict(box=3.0, pointwise=False, anchor="all", relgain=True, collocation=True, q_abs=5e-4, i_rel=0.01, tau_e_ms=2.0,
           freq_init_scale=0.5, iters=3000, h_I=10, sg_w=5)
R = []
for f in glob.glob(os.path.join(ROOT, "results", "*.json")):
    r = json.load(open(f))
    c = r["cfg"]
    if c["seed"] not in SEEDS or c["method"] == "EM-RHPN" or "train_kw" in c:   # designed-excitation runs are read from app_results
        continue
    if any(k in c for k in ("size", "anchor_joint", "n_train", "gam_oracle", "exact")):   # bias studies (analyze_bias.py, analyze_round2.py)
        continue
    for k in ("sg_w", "pointwise", "box"):
        c.setdefault(k, DEF[k])
    R.append(r)
print(len(R), "results (DeLaN / QS / BB)")


def sel(system, trans, method, sensing, **kw):
    want = dict(DEF); want.update(kw)
    out = {}
    for r in R:
        c = r["cfg"]
        if (c["system"], c["trans"], c["method"], c["sensing"]) != (system, trans, method, sensing):
            continue
        keys = ["q_abs", "i_rel", "tau_e_ms", "iters", "sg_w"] if method == "BB" else list(want)
        if all(c.get(k) == want[k] for k in keys):
            out[c["seed"]] = r
    return [out[s] for s in sorted(out)]


def arr(v):
    return np.asarray([x for x in v if x is not None and np.isfinite(x)], float)


def ms(v, fmt="{:.2f}"):
    v = arr(v)
    if len(v) == 0:
        return "--"
    sd = v.std(ddof=1) if len(v) > 1 else 0.0
    return (fmt + r"$\pm$" + fmt).format(v.mean(), sd)


def mn(v, fmt="{:.1f}"):
    v = arr(v)
    return fmt.format(v.mean()) if len(v) else "--"


def mean(v):
    v = arr(v)
    return round(float(v.mean()), 3) if len(v) else None


def relerr(r, k, joints=None):
    t, e = np.array(r["el_true"][k]), np.array(r["el_est"][k])
    err = 100 * np.abs(e - t) / np.abs(t)
    return err if joints is None else err[joints]


def paired(a, b):
    """mean difference a-b and 95% t-interval over paired seeds"""
    from scipy import stats
    d = np.asarray(a) - np.asarray(b)
    if len(d) < 2:
        return None
    h = stats.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d))
    return [round(float(d.mean()), 3), round(float(d.mean() - h), 3), round(float(d.mean() + h), 3)]


METH = [("EM-DeLaN", "I", "EM-DeLaN (current paper)"), ("QS-DeLaN", "I", "QS-DeLaN"), ("BB", "I", "Black box"),
        ("EM-DeLaN", "V", "EM-DeLaN (current paper)"), ("QS-DeLaN", "V", "QS-DeLaN"), ("BB", "V", "Black box")]
CASES = [("2R", "gear"), ("2R", "coupled"), ("3R", "gear"), ("3R", "coupled")]
facts = {}

# ---------------------------------------------------------------- main table
lines = []
for k, (m, s, lab) in enumerate(METH):
    if k == 0:
        lines.append(r"\multicolumn{9}{l}{\textit{Configuration I: motor angles, currents and voltages}}\\")
    if k == 3:
        lines.append(r"\midrule")
        lines.append(r"\multicolumn{9}{l}{\textit{Configuration V: motor angles and voltages only}}\\")
    row = [r"\quad " + lab]
    for sysn, tr in CASES:
        rs = sel(sysn, tr, m, s)
        row.append(ms([r["roll_id"]["nrmse_xd"] for r in rs], "{:.2f}"))
        row.append(ms([r["roll_id"]["nrmse_i"] for r in rs], "{:.2f}") if not (m == "BB" and s == "V") else "--")
        facts[f"n_{sysn}_{tr}_{m}_{s}"] = len(rs)
        facts[f"main_{sysn}_{tr}_{m}_{s}"] = dict(xd=mean([r["roll_id"]["nrmse_xd"] for r in rs]),
                                                 i=mean([r["roll_id"]["nrmse_i"] for r in rs]))
    lines.append(" & ".join(row) + r" \\")
open(os.path.join(TAB, "main.tex"), "w").write("\n".join(lines) + "\n")
# paired comparisons EM vs QS and EM-V vs EM-I
for sysn, tr in CASES:
    for s in ("I", "V"):
        a, b = sel(sysn, tr, "EM-DeLaN", s), sel(sysn, tr, "QS-DeLaN", s)
        sa = {r["cfg"]["seed"]: r for r in a}; sb = {r["cfg"]["seed"]: r for r in b}
        com = sorted(set(sa) & set(sb))
        if com:
            facts[f"pair_EMvsQS_{sysn}_{tr}_{s}"] = dict(
                xd=paired([sa[x]["roll_id"]["nrmse_xd"] for x in com], [sb[x]["roll_id"]["nrmse_xd"] for x in com]),
                i=paired([sa[x]["roll_id"]["nrmse_i"] for x in com], [sb[x]["roll_id"]["nrmse_i"] for x in com]),
                ratio_xd=round(float(np.mean([sb[x]["roll_id"]["nrmse_xd"] for x in com]) /
                                     np.mean([sa[x]["roll_id"]["nrmse_xd"] for x in com])), 2))
    a, b = sel(sysn, tr, "EM-DeLaN", "V"), sel(sysn, tr, "EM-DeLaN", "I")
    facts[f"gap_V_minus_I_{sysn}_{tr}"] = round(float(np.mean([r["roll_id"]["nrmse_xd"] for r in a]) -
                                                     np.mean([r["roll_id"]["nrmse_xd"] for r in b])), 3)
    bb = sel(sysn, tr, "BB", "V")
    facts[f"bb_ratio_{sysn}_{tr}"] = round(float(np.mean([r["roll_id"]["nrmse_xd"] for r in bb]) /
                                                 np.mean([r["roll_id"]["nrmse_xd"] for r in a])), 2)

# ---------------------------------------------------------------- OOD table
def ood_cell(rs, key):
    vals = [r[key]["nrmse_xd"] for r in rs if key in r]
    if not vals:
        return "--"
    nd = sum(1 for r in rs if key in r and r[key]["diverged"] > 0)
    return f"{np.median(vals):.1f}" + (f"$^{{\\dagger{nd}}}$" if nd else "")


lines = []
for k, (m, s, lab) in enumerate(METH):
    if k == 0:
        lines.append(r"\multicolumn{7}{l}{\textit{Configuration I}}\\")
    if k == 3:
        lines.append(r"\midrule\multicolumn{7}{l}{\textit{Configuration V}}\\")
    row = [r"\quad " + lab]
    for sysn in ("2R", "3R"):
        rs = sel(sysn, "gear", m, s) + sel(sysn, "coupled", m, s)
        for key in ("roll_id", "roll_freq", "roll_range"):
            row.append(ood_cell(rs, key))
            facts[f"ood_{sysn}_{m}_{s}_{key}"] = round(float(np.median([r[key]["nrmse_xd"] for r in rs if key in r])), 2) if rs else None
    lines.append(" & ".join(row) + r" \\")
open(os.path.join(TAB, "ood.tex"), "w").write("\n".join(lines) + "\n")

# ---------------------------------------------------------------- parameter table
lines = []
for m, s, lab in METH:
    if m == "BB":
        continue
    for sysn in ("2R", "3R"):
        rs = sel(sysn, "gear", m, s) + sel(sysn, "coupled", m, s)
        n = 2 if sysn == "2R" else 3
        nonanch = list(range(1, n))
        row = [f"{lab.replace(' (current paper)', '')} ({s})", sysn]
        row.append(r"meas." if s == "V" else mn([relerr(r, "R").mean() for r in rs], "{:.2f}"))
        row.append("--" if m == "QS-DeLaN" else mn([relerr(r, "L").mean() for r in rs], "{:.1f}"))
        row.append(mn([relerr(r, "Ke").mean() for r in rs], "{:.2f}"))
        row.append(mn([relerr(r, "gam", nonanch).mean() for r in rs], "{:.1f}"))
        row.append(mn([100 * r["mech"]["M_err"] for r in rs], "{:.1f}"))
        lines.append(" & ".join(row) + r" \\")
        facts[f"par_{sysn}_{m}_{s}"] = dict(R=mean([relerr(r, "R").mean() for r in rs]), L=mean([relerr(r, "L").mean() for r in rs]),
                                           Ke=mean([relerr(r, "Ke").mean() for r in rs]),
                                           gam=mean([relerr(r, "gam", nonanch).mean() for r in rs]),
                                           M=mean([100 * r["mech"]["M_err"] for r in rs]),
                                           indef_max=max([r["mech"]["indef"] for r in rs]) if rs else None)
        if rs:
            facts[f"gam_est_{sysn}_{m}_{s}"] = [round(float(np.mean([r["el_est"]["gam"][j] for r in rs])), 3) for j in range(n)]
            facts[f"gam_true_{sysn}"] = [round(v, 3) for v in rs[0]["el_true"]["gam"]]
            facts[f"ijoint_{sysn}_{m}_{s}"] = [round(float(np.mean([r["roll_id"]["nrmse_i_joint"][j] for r in rs])), 2) for j in range(n)]
open(os.path.join(TAB, "params.tex"), "w").write("\n".join(lines) + "\n")

# ---------------------------------------------------------------- anchoring table
lines = []
ANCH = [("I", dict(), "I: $\\gamma_1=1$, other $\\gamma_k$ learned"),
        ("I", dict(relgain=False), "I: all $\\gamma_k=1$"),
        ("V", dict(anchor="all"), "V (c): all $R_k$ measured, $\\gamma$ learned"),
        ("V", dict(anchor="comp"), "V (b): $R_1$ measured, all $\\gamma_k=1$"),
        ("V", dict(anchor="none"), "V (d): no $R$ measured, all $\\gamma_k=1$")]
for sysn in ("2R", "3R"):
    eta = SYSTEMS[sysn]("coupled").mot.eta
    lines.append(r"\multicolumn{6}{l}{\textit{" + sysn + r" coupled}}\\")
    for s, kw, lab in ANCH:
        rs = sel(sysn, "coupled", "EM-DeLaN", s, **kw)
        tag = f"anch_{sysn}_{s}_{kw.get('anchor', 'all')}_{kw.get('relgain', True)}"
        if not rs:
            lines.append(r"\quad " + lab + r" & -- & -- & -- & -- & -- \\"); continue
        ratio = [np.array(r["el_est"]["R"]) / np.array(r["el_true"]["R"]) for r in rs]
        row = [r"\quad " + lab,
               ms([r["roll_id"]["nrmse_xd"] for r in rs], "{:.2f}"),
               ms([r["roll_id"]["nrmse_i"] for r in rs], "{:.1f}"),
               "/".join(f"{np.mean([x[j] for x in ratio]):.3f}" for j in range(len(eta))),
               "/".join(f"{np.std([x[j] for x in ratio], ddof=1):.3f}" for j in range(len(eta))),
               mn([100 * r["mech"]["M_err"] for r in rs], "{:.1f}")]
        lines.append(" & ".join(row) + r" \\")
        facts[tag] = dict(n=len(rs), xd=mean([r["roll_id"]["nrmse_xd"] for r in rs]), i=mean([r["roll_id"]["nrmse_i"] for r in rs]),
                          M=mean([100 * r["mech"]["M_err"] for r in rs]),
                          Rratio=[[round(float(x[j]), 3) for x in ratio] for j in range(len(eta))],
                          Keratio=[[round(r["el_est"]["Ke"][j] / r["el_true"]["Ke"][j], 3) for r in rs] for j in range(len(eta))],
                          Lratio=[[round(r["el_est"]["L"][j] / r["el_true"]["L"][j], 3) for r in rs] for j in range(len(eta))],
                          gam=mean([relerr(r, "gam", list(range(1, len(eta)))).mean() for r in rs]))
open(os.path.join(TAB, "anchor.tex"), "w").write("\n".join(lines) + "\n")

# ---------------------------------------------------------------- ablation table
lines = []
def abl_row(lab, sysns, s, **kw):
    row = [lab]
    for sysn in ("2R", "3R"):
        if sysn not in sysns:
            row += ["--"] * 4; continue
        rs = sel(sysn, "coupled", "EM-DeLaN", s, **kw)
        n = 2 if sysn == "2R" else 3
        row += [ms([r["roll_id"]["nrmse_xd"] for r in rs], "{:.2f}"), mn([100 * r["mech"]["M_err"] for r in rs], "{:.1f}"),
                mn([relerr(r, "gam", list(range(1, n))).mean() for r in rs], "{:.1f}"),
                mn([relerr(r, "L").mean() for r in rs], "{:.1f}")]
        facts[f"abl_{lab}_{sysn}"] = dict(n=len(rs), xd=mean([r["roll_id"]["nrmse_xd"] for r in rs]),
                                         M=mean([100 * r["mech"]["M_err"] for r in rs]),
                                         gam=mean([relerr(r, "gam", list(range(1, n))).mean() for r in rs]),
                                         L=mean([relerr(r, "L").mean() for r in rs]))
    lines.append(" & ".join(row) + r" \\")


lines.append(r"\multicolumn{9}{l}{\textit{Configuration I}}\\")
abl_row(r"\quad Window-integrated torque balance", ("2R", "3R"), "I")
abl_row(r"\quad Pointwise torque residual", ("2R", "3R"), "I", pointwise=True)
lines.append(r"\midrule\multicolumn{9}{l}{\textit{Configuration V}}\\")
abl_row(r"\quad 11-sample derivative filter", ("2R", "3R"), "V")
abl_row(r"\quad 7-sample derivative filter", ("2R",), "V", sg_w=3)
abl_row(r"\quad 21-sample derivative filter", ("2R",), "V", sg_w=10)
open(os.path.join(TAB, "ablation.tex"), "w").write("\n".join(lines) + "\n")


# ---------------------------------------------------------------- figure helpers
def plain_ticks(ax, axis="y"):
    a = ax.yaxis if axis == "y" else ax.xaxis
    if (ax.get_yscale() if axis == "y" else ax.get_xscale()) == "log":
        lo, hi = ax.get_ylim() if axis == "y" else ax.get_xlim()
        a.set_major_locator(LogLocator(base=10, subs=(1.0, 2.0, 5.0) if hi / lo < 1e3 else (1.0,)))
    a.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    a.set_minor_formatter(NullFormatter())


def band(ax, x, vals, color, marker, ls, label):
    mu = np.array([np.mean(v) if len(v) else np.nan for v in vals])
    sd = np.array([np.std(v, ddof=1) if len(v) > 1 else 0 for v in vals])
    ax.plot(x, mu, color=color, marker=marker, ls=ls, label=label, markeredgecolor="white", markeredgewidth=0.6)
    ax.fill_between(x, np.maximum(mu - sd, mu / 3), mu + sd, color=color, alpha=0.15, lw=0)
    return mu


# ---------------------------------------------------------------- figure + table: electrical time constant sweep
TAUE = [0.2, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0]
p2 = SYSTEMS["2R"]("coupled"); tm2 = p2.tau_m()
tau_tab = {}
fig, axs = plt.subplots(1, 3, figsize=(7.0, 2.3))
for m, col, mk, ls, lab in [("EM-DeLaN", C1, "o", "-", "EM-DeLaN"), ("QS-DeLaN", C2, "s", "--", "QS-DeLaN")]:
    rsets = [sel("2R", "coupled", m, "V", tau_e_ms=te) for te in TAUE]
    xs = band(axs[0], TAUE, [[r["roll_id"]["nrmse_xd"] for r in rs] for rs in rsets], col, mk, ls, lab)
    ii = band(axs[1], TAUE, [[r["roll_id"]["nrmse_i"] for r in rs] for rs in rsets], col, mk, ls, lab)
    tau_tab[m] = dict(xd=[mean([r["roll_id"]["nrmse_xd"] for r in rs]) for rs in rsets],
                      xd_sd=[round(float(np.std([r["roll_id"]["nrmse_xd"] for r in rs], ddof=1)), 3) if len(rs) > 1 else None for rs in rsets],
                      i=[mean([r["roll_id"]["nrmse_i"] for r in rs]) for rs in rsets],
                      n=[len(rs) for rs in rsets],
                      Ke=[mean([relerr(r, "Ke").mean() for r in rs]) for rs in rsets],
                      M=[mean([100 * r["mech"]["M_err"] for r in rs]) for rs in rsets],
                      L=[mean([relerr(r, "L").mean() for r in rs]) for rs in rsets] if m == "EM-DeLaN" else None)
    if m == "EM-DeLaN":
        band(axs[2], TAUE, [[relerr(r, "L").mean() for r in rs] for rs in rsets], col, mk, ls, "EM-DeLaN, $L$")
        band(axs[2], TAUE, [[relerr(r, "Ke").mean() for r in rs] for rs in rsets], C3, "^", "-.", "EM-DeLaN, $K_e$")
    else:
        band(axs[2], TAUE, [[relerr(r, "Ke").mean() for r in rs] for rs in rsets], col, mk, ls, "QS-DeLaN, $K_e$")
for ax, t, yl in [(axs[0], "(a) velocity rollout", "nRMSE$_{\\dot x}$ (%)"),
                  (axs[1], "(b) implied-current rollout", "nRMSE$_{i}$ (%)"),
                  (axs[2], "(c) parameter error", "mean relative error (%)")]:
    ax.set_xscale("log"); ax.set_yscale("log"); plain_ticks(ax); plain_ticks(ax, "x")
    ax.set_xticks(TAUE); ax.set_xticklabels([f"{v:g}" for v in TAUE])
    ax.set_xlabel("electrical time constant $\\tau_e$ (ms)")
    ax.set_ylabel(yl); ax.set_title(t, fontsize=8, color=INK)
    # epsilon = 1/4 for the faster motor (tau_m of joint 2)
    ax.axvline(0.25 * tm2.min() * 1e3, color=INK2, lw=0.7, ls=":")
axs[0].legend(loc="upper left"); axs[2].legend(loc="upper left", fontsize=6)
fig.tight_layout(); fig.savefig(os.path.join(FIG, "taue.pdf")); plt.close(fig)
facts["taue"] = dict(taue=TAUE, tau_m_ms=[round(v * 1e3, 1) for v in tm2], eps=[[round(te * 1e-3 / v, 4) for v in tm2] for te in TAUE],
                     **tau_tab)
# table rows: tau_e, eps_max, EM xd, QS xd, ratio, EM i, QS i, EM L err
lines = []
for k, te in enumerate(TAUE):
    em, qs = tau_tab["EM-DeLaN"], tau_tab["QS-DeLaN"]
    fmt = lambda v, f="{:.2f}": "--" if v is None else f.format(v)
    ratio = (qs["xd"][k] / em["xd"][k]) if (em["xd"][k] and qs["xd"][k]) else None
    lines.append(f"{te:g} & {te * 1e-3 / tm2.min():.3f} & {fmt(em['xd'][k])} & {fmt(qs['xd'][k])} & {fmt(ratio)} & "
                 f"{fmt(em['i'][k], '{:.1f}')} & {fmt(qs['i'][k], '{:.1f}')} & {fmt(em['L'][k], '{:.1f}')} \\\\")
open(os.path.join(TAB, "taue.tex"), "w").write("\n".join(lines) + "\n")

# ---------------------------------------------------------------- figure: frequency-domain quasi-static error (theory)
fig, ax = plt.subplots(1, 1, figsize=(3.4, 2.3))
Om = np.logspace(-1.5, 2.5, 300)
for eps, col, ls in [(0.01, C1, "-"), (0.05, C2, "--"), (0.25, C3, "-."), (1.0, C4, ":")]:
    E = eps * Om ** 2 / np.sqrt(1 + Om ** 2)
    ax.plot(Om, 100 * E, color=col, ls=ls, label=f"$\\varepsilon={eps:g}$")
ax.set_xscale("log"); ax.set_yscale("log"); ax.set_ylim(0.1, 1000); plain_ticks(ax); plain_ticks(ax, "x")
ax.set_xlabel("$\\Omega=\\omega\\tau_m$"); ax.set_ylabel("$E(\\Omega)$ (%)")
ax.legend(loc="upper left")
fig.tight_layout(); fig.savefig(os.path.join(FIG, "qs_error.pdf")); plt.close(fig)

# ---------------------------------------------------------------- figure: encoder-noise sweep (EM-DeLaN only)
NOISE = [1e-4, 5e-4, 2e-3, 5e-3]
fig, axs = plt.subplots(1, 3, figsize=(7.0, 2.3))
rsets = [sel("2R", "coupled", "EM-DeLaN", "V", q_abs=qn) for qn in NOISE]
band(axs[0], NOISE, [[r["roll_id"]["nrmse_xd"] for r in rs] for rs in rsets], C1, "o", "-", "EM-DeLaN")
band(axs[1], NOISE, [[r["roll_id"]["nrmse_i"] for r in rs] for rs in rsets], C1, "o", "-", "EM-DeLaN")
band(axs[2], NOISE, [[relerr(r, "L").mean() for r in rs] for rs in rsets], C1, "o", "-", "$L$")
band(axs[2], NOISE, [[relerr(r, "Ke").mean() for r in rs] for rs in rsets], C3, "^", "-.", "$K_e$")
band(axs[2], NOISE, [[100 * r["mech"]["M_err"] for r in rs] for rs in rsets], C4, "s", "--", "$\\widehat{M}$")
facts["noise"] = {f"{qn:g}": dict(n=len(rs), xd=mean([r["roll_id"]["nrmse_xd"] for r in rs]), i=mean([r["roll_id"]["nrmse_i"] for r in rs]),
                                  L=mean([relerr(r, "L").mean() for r in rs]), Ke=mean([relerr(r, "Ke").mean() for r in rs]),
                                  M=mean([100 * r["mech"]["M_err"] for r in rs])) for qn, rs in zip(NOISE, rsets)}
for ax, t, yl in [(axs[0], "(a) velocity rollout", "nRMSE$_{\\dot x}$ (%)"),
                  (axs[1], "(b) implied-current rollout", "nRMSE$_{i}$ (%)"),
                  (axs[2], "(c) parameter and inertia error", "mean relative error (%)")]:
    ax.set_xscale("log"); ax.set_yscale("log"); plain_ticks(ax)
    ax.set_xticks(NOISE); ax.set_xticklabels(["0.1", "0.5", "2", "5"]); ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xlabel("encoder noise $\\sigma_q$ (mrad, motor)")
    ax.set_ylabel(yl); ax.set_title(t, fontsize=8, color=INK)
axs[2].legend(loc="upper left", fontsize=6)
fig.tight_layout(); fig.savefig(os.path.join(FIG, "noise.pdf")); plt.close(fig)

# ---------------------------------------------------------------- figure: anchoring theory check
fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.5))
mk = {"2R": "o", "3R": "s"}
pts = []
for sysn in ("2R", "3R"):
    eta = SYSTEMS[sysn]("coupled").mot.eta
    for anchor, col, lab in [("all", C1, "(c) $\\widehat L_k/L_k$"), ("comp", C2, "(b) $\\widehat R_k/R_k$")]:
        rs = sel(sysn, "coupled", "EM-DeLaN", "V", anchor=anchor)
        pred = np.ones(len(eta)) if anchor == "all" else eta[0] / eta
        key = "L" if anchor == "all" else "R"
        for r in rs:
            obs = np.array(r["el_est"][key]) / np.array(r["el_true"][key])
            for j in range(len(eta)):
                if anchor == "all" or j > 0:
                    pts.append((sysn, anchor, j, pred[j], obs[j]))
                    axs[0].scatter(pred[j] + 0.004 * (j - 1), obs[j], color=col, marker=mk[sysn],
                                   s=18, edgecolors="white", linewidths=0.5, zorder=3,
                                   label=f"{lab}, {sysn}" if (r is rs[0] and j == len(eta) - 1) else None)
if pts:
    allv = [p[3] for p in pts] + [p[4] for p in pts]
    lo, hi = min(allv) - 0.05, max(allv) + 0.05
    axs[0].plot([lo, hi], [lo, hi], color=INK2, lw=0.8, ls=":", zorder=1)
    axs[0].set_xlim(lo, hi); axs[0].set_ylim(lo, hi)
axs[0].set_xlabel("predicted ratio (Corollary 1)")
axs[0].set_ylabel("identified ratio")
axs[0].set_title("(a) identified/true constants of unmeasured quantities", fontsize=8, color=INK)
axs[0].legend(loc="upper left", fontsize=6)
for k, (sysn, anchor, jj) in enumerate((("2R", "none", (0, 1)), ("3R", "comp", (1, 2)))):
    eta = SYSTEMS[sysn]("coupled").mot.eta
    rs = sel(sysn, "coupled", "EM-DeLaN", "V", anchor=anchor)
    if not rs:
        continue
    a, b = jj
    ra = [r["el_est"]["R"][a] / r["el_true"]["R"][a] for r in rs]
    inv = [(r["el_est"]["R"][a] * eta[a] / r["el_true"]["R"][a]) / (r["el_est"]["R"][b] * eta[b] / r["el_true"]["R"][b]) for r in rs]
    xs = np.arange(len(rs)) + k * (len(rs) + 4)
    centres = globals().setdefault('_centres', []); centres.append(xs.mean())
    axs[1].scatter(xs, ra, color=C2, marker=mk[sysn], s=20, edgecolors="white", linewidths=0.5,
                   label="$\\widehat R_a/R_a$ (scale, undetermined)" if k == 0 else None, zorder=3)
    axs[1].scatter(xs, inv, color=C1, marker=mk[sysn], s=20, edgecolors="white", linewidths=0.5,
                   label="$(\\widehat R_a\\eta_a/R_a)/(\\widehat R_b\\eta_b/R_b)$ (invariant)" if k == 0 else None, zorder=3)
    facts[f"inv_{sysn}_{anchor}_Ra"] = [round(v, 3) for v in ra]
    facts[f"inv_{sysn}_{anchor}"] = [round(v, 4) for v in inv]
for sysn in ("2R", "3R"):
    eta = SYSTEMS[sysn]("coupled").mot.eta
    for anchor in ("none", "comp"):
        rs = sel(sysn, "coupled", "EM-DeLaN", "V", anchor=anchor)
        facts[f"{anchor}_{sysn}_invariant12"] = [round((r["el_est"]["R"][0] * eta[0] / r["el_true"]["R"][0]) /
                                                       (r["el_est"]["R"][1] * eta[1] / r["el_true"]["R"][1]), 4) for r in rs]
axs[1].axhline(1.0, color=INK2, lw=0.8, ls=":")
axs[1].set_xticks(globals().get('_centres', [2, 8])); axs[1].set_xticklabels(["2R, rule (d), $a,b=1,2$", "3R, rule (b), $a,b=2,3$"]); axs[1].grid(axis="x", visible=False)
axs[1].set_ylabel("ratio")
axs[1].set_title("(b) unanchored scale vs. predicted invariant", fontsize=8, color=INK)
axs[1].legend(loc="upper left", fontsize=6)
fig.tight_layout(); fig.savefig(os.path.join(FIG, "anchoring.pdf")); plt.close(fig)

# ---------------------------------------------------------------- motor table rows
rows = []
for sysn in ("2R", "3R"):
    p = SYSTEMS[sysn]("gear"); mo = p.mot; tm = p.tau_m()
    for j in range(p.n):
        rows.append(f"{sysn} J{j + 1} & {mo.R[j]:.1f} & {mo.L[j] * 1e3:.1f} & {mo.Ke[j]:.2f} & "
                    f"{mo.Jm[j]:.1e} & {mo.eta[j]:.2f} & {mo.L[j] / mo.R[j] * 1e3:.1f} & {tm[j] * 1e3:.0f} \\\\")
open(os.path.join(TAB, "motors.tex"), "w").write("\n".join(rows) + "\n")
facts["tau_m_ms"] = {f"{s}_{t}": [round(v * 1e3, 1) for v in SYSTEMS[s](t).tau_m()] for s in ("2R", "3R") for t in ("gear", "coupled")}

# ---------------------------------------------------------------- applications
APPR = {}
for f in glob.glob(os.path.join(ROOT, "app_results", "*_coupled_*.json")):
    r = json.load(open(f))
    if r["seed"] in SEEDS:
        APPR.setdefault(r["system"], []).append(r)
for s in APPR:
    APPR[s].sort(key=lambda r: r["seed"])
facts["app_n"] = {s: len(v) for s, v in APPR.items()}

KIND = [("none", "Feedback only"), ("qs", "QS-DeLaN feedforward"), ("em", "EM-DeLaN feedforward (current paper)"),
        ("oracle", "True-model feedforward")]
lines = []
for kind, lab in KIND:
    row = [lab]
    for s in ("2R", "3R"):
        rs = APPR.get(s, [])
        row += [ms([r["control"][kind]["rms_theta_mrad"] for r in rs], "{:.2f}" if kind != "none" else "{:.0f}"),
                ms([r["control"][kind]["max_theta_mrad"] for r in rs], "{:.1f}" if kind != "none" else "{:.0f}")]
        facts[f"ctrl_{s}_{kind}"] = dict(rms=mean([r["control"][kind]["rms_theta_mrad"] for r in rs]),
                                        mx=mean([r["control"][kind]["max_theta_mrad"] for r in rs]),
                                        sat=max([r["control"][kind]["sat"] for r in rs]) if rs else None,
                                        vrms=mean([r["control"][kind]["v_rms"] for r in rs]))
    lines.append(" & ".join(row) + r" \\")
open(os.path.join(TAB, "control.tex"), "w").write("\n".join(lines) + "\n")
for s in APPR:
    rs = APPR[s]
    facts[f"ctrl_{s}_ratio_qs_em"] = round(float(np.mean([r["control"]["qs"]["rms_theta_mrad"] / r["control"]["em"]["rms_theta_mrad"] for r in rs])), 2)
    facts[f"ctrl_{s}_em_better_all"] = all(r["control"]["em"]["rms_theta_mrad"] < r["control"]["qs"]["rms_theta_mrad"] for r in rs)

OBS = [("qs", "QS-DeLaN"), ("em", "EM-DeLaN (current paper)"), ("oracle", "True model")]
lines = []
for s in ("2R", "3R"):
    rs = APPR.get(s, [])
    lines.append(r"\multicolumn{7}{l}{\textit{" + s + r" coupled}}\\")
    for kind, lab in OBS:
        det = sum(r["observer"][kind]["detected"] for r in rs); tot = sum(r["observer"][kind]["n_pulses"] for r in rs)
        row = [r"\quad " + lab, ms([r["observer"][kind]["i_nrmse"] for r in rs], "{:.1f}"),
               ms([r["observer"][kind]["tau_hold_rel"] for r in rs], "{:.1f}"),
               ms([r["observer"][kind]["quiet_rms_rel"] for r in rs], "{:.1f}"),
               f"{det}/{tot}", mn([r["observer"][kind]["delay_ms"] for r in rs], "{:.0f}"),
               mn([100 * r["observer"][kind]["false_alarm_frac"] for r in rs], "{:.2f}")]
        lines.append(" & ".join(row) + r" \\")
        facts[f"obs_{s}_{kind}"] = dict(i=mean([r["observer"][kind]["i_nrmse"] for r in rs]),
                                       hold=mean([r["observer"][kind]["tau_hold_rel"] for r in rs]),
                                       quiet=mean([r["observer"][kind]["quiet_rms_rel"] for r in rs]),
                                       det=f"{det}/{tot}", delay=mean([r["observer"][kind]["delay_ms"] for r in rs]),
                                       fa=mean([100 * r["observer"][kind]["false_alarm_frac"] for r in rs]))
open(os.path.join(TAB, "observer.tex"), "w").write("\n".join(lines) + "\n")

lines = []
for s in ("2R", "3R"):
    rs = APPR.get(s, [])
    if not rs:
        continue
    rt = [r["rtrack"] for r in rs]
    row = [s, ms([np.mean(x["R_initial_rel_err_final"]) for x in rt], "{:.1f}"),
           ms([x["R_track_mean_rel_err"] for x in rt], "{:.2f}"),
           ms([np.mean(x["R_track_final_rel_err"]) for x in rt], "{:.2f}"),
           ms([np.mean(x["dT_hat_final"]) for x in rt], "{:.1f}") + f" ({rt[0]['dT_true_final']:.1f})",
           ms([x["roll_fixedR"]["nrmse_xd"] for x in rt], "{:.2f}"), ms([x["roll_trackedR"]["nrmse_xd"] for x in rt], "{:.2f}"),
           ms([x["roll_fixedR"]["nrmse_i"] for x in rt], "{:.1f}"), ms([x["roll_trackedR"]["nrmse_i"] for x in rt], "{:.1f}")]
    lines.append(" & ".join(row) + r" \\")
    facts[f"rt_{s}"] = dict(init=mean([np.mean(x["R_initial_rel_err_final"]) for x in rt]),
                           track=mean([x["R_track_mean_rel_err"] for x in rt]),
                           final=mean([np.mean(x["R_track_final_rel_err"]) for x in rt]),
                           dT=mean([np.mean(x["dT_hat_final"]) for x in rt]), dT_true=rt[0]["dT_true_final"],
                           xd_fixed=mean([x["roll_fixedR"]["nrmse_xd"] for x in rt]), xd_tr=mean([x["roll_trackedR"]["nrmse_xd"] for x in rt]),
                           i_fixed=mean([x["roll_fixedR"]["nrmse_i"] for x in rt]), i_tr=mean([x["roll_trackedR"]["nrmse_i"] for x in rt]),
                           ij_tr=[mean([x["roll_trackedR"]["nrmse_i_joint"][j] for x in rt]) for j in range(len(rt[0]["roll_trackedR"]["nrmse_i_joint"]))])
open(os.path.join(TAB, "rtrack.tex"), "w").write("\n".join(lines) + "\n")

# application figure (2R coupled, seed 1)
tp = os.path.join(ROOT, "app_results", "2R_coupled_1_traces.npz")
if os.path.exists(tp):
    z = np.load(tp)
    fig, axs = plt.subplots(1, 3, figsize=(7.0, 2.4))
    t = z["c_t"]; eth = z["c_eth"]; nt = int(z["c_n_traj"])
    kinds = ["none", "qs", "em", "oracle"]
    sl = slice(1000, 3000)
    for c, (k, col, ls, lab) in enumerate([("qs", C2, "--", "QS-DeLaN"), ("em", C1, "-", "EM-DeLaN"), ("oracle", INK2, ":", "true model")]):
        idx = kinds.index(k) * nt
        axs[0].plot(t[sl], 1e3 * eth[idx, sl, 1], color=col, ls=ls, lw=1.0, label=lab)
    axs[0].set_xlabel("time (s)"); axs[0].set_ylabel("joint 2 error (mrad)")
    axs[0].set_title("(a) tracking error with feedforward", fontsize=8, color=INK); axs[0].legend(loc="lower left", fontsize=6)
    to = z["o_t"]
    axs[1].plot(to, z["o_truth"], color=INK, lw=1.6, label="$\\tau_{\\mathrm{ext}}/\\eta_1$")
    axs[1].plot(to, z["o_qs"], color=C2, ls="--", lw=1.0, label="QS-DeLaN")
    axs[1].plot(to, z["o_em"], color=C1, lw=1.0, label="EM-DeLaN")
    axs[1].set_xlabel("time (s)"); axs[1].set_ylabel("motor-side torque (N m)")
    axs[1].set_title(f"(b) external torque, motor {int(z['o_joint']) + 1}", fontsize=8, color=INK); axs[1].legend(loc="lower left", fontsize=6)
    tr = z["r_t"]
    for j, col in zip(range(z["r_R_hat"].shape[1]), (C1, C3)):
        axs[2].plot(tr, z["r_R_hat"][:, j], color=col, lw=0.9, label=f"estimate, motor {j + 1}")
    axs[2].plot(tr, z["r_R_true"][:, 0], color=INK, lw=1.4, ls="--", label="true")
    axs[2].set_xlabel("time (s)"); axs[2].set_ylabel("$\\widehat R_k/R_{k,20^\\circ}$")
    axs[2].set_title("(c) resistance under heating", fontsize=8, color=INK); axs[2].legend(loc="lower right", fontsize=6)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, "applications.pdf")); plt.close(fig)

# ---------------------------------------------------------------- excitation design
EX = sorted([r for r in (json.load(open(f)) for f in glob.glob(os.path.join(ROOT, "app_results", "excitation_3R_*.json")))
             if r["seed"] in SEEDS], key=lambda r: r["seed"])
facts["exc_n"] = len(EX)
if EX:
    base = {se: {r["cfg"]["seed"]: r for r in sel("3R", "coupled", "EM-DeLaN", se)} for se in ("I", "V")}
    lines = []
    for se in ("I", "V"):
        b = [base[se][r["seed"]] for r in EX if r["seed"] in base[se]]
        d = [r[f"designed_{se}"] for r in EX]
        g_b = [relerr(x, "gam", [1, 2]).mean() for x in b]
        g_d = [np.mean(100 * np.abs(np.array(x["gam"])[1:] - np.array(x["gam_true"])[1:]) / np.array(x["gam_true"])[1:]) for x in d]
        tr = [SYSTEMS["3R"]("coupled").mot]
        Lt = np.array(b[0]["el_true"]["L"]); Ket = np.array(b[0]["el_true"]["Ke"])
        for lab, rowv in (("default", (g_b, [100 * x["mech"]["M_err"] for x in b], [relerr(x, "L").mean() for x in b],
                                       [relerr(x, "Ke").mean() for x in b], [x["roll_id"]["nrmse_xd"] for x in b],
                                       [x["roll_id"]["nrmse_i"] for x in b])),
                          ("designed", (g_d, [100 * x["M_err"] for x in d], [np.mean(100 * np.abs(np.array(x["L"]) - Lt) / Lt) for x in d],
                                        [np.mean(100 * np.abs(np.array(x["Ke"]) - Ket) / Ket) for x in d],
                                        [x["roll"]["nrmse_xd"] for x in d], [x["roll"]["nrmse_i"] for x in d]))):
            g, M_, L_, K_, xd_, i_ = rowv
            lines.append(f"{se} & {lab} & " + " & ".join([ms(g, "{:.1f}"), ms(M_, "{:.1f}"), ms(L_, "{:.1f}"), ms(K_, "{:.2f}"),
                                                         ms(xd_, "{:.2f}"), ms(i_, "{:.1f}")]) + r" \\")
            facts[f"exc_{se}_{lab}"] = dict(gam=mean(g), M=mean(M_), L=mean(L_), Ke=mean(K_), xd=mean(xd_), i=mean(i_))
        facts[f"exc_{se}_gam_pair"] = paired(g_d, g_b)
    open(os.path.join(TAB, "excitation.tex"), "w").write("\n".join(lines) + "\n")
    facts["exc_chosen"] = [(r["chosen"]["yaw_amp"], r["chosen"]["ref_fmax"], round(r["phi_gain"], 2)) for r in EX]
    facts["exc_candidates_seed1"] = EX[0]["candidates"]

# ---------------------------------------------------------------- compute summary
comp = {}
for m, s, lab in METH:
    for sysn in ("2R", "3R"):
        rs = sel(sysn, "gear", m, s) + sel(sysn, "coupled", m, s)
        if rs:
            comp[f"{sysn}/{m}-{s}"] = dict(nparams=int(np.median([r["nparams"] for r in rs])),
                                           train=round(float(np.mean([r["train_time"] for r in rs])), 0),
                                           roll=round(float(np.mean([r["roll_time"] for r in rs])), 1))
facts["compute"] = comp
json.dump(facts, open(os.path.join(OUT, "facts.json"), "w"), indent=1, default=str)
print(json.dumps({k: v for k, v in facts.items() if not k.startswith("n_")}, default=str)[:6000])
