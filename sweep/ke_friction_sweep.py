"""Back-EMF / viscous-friction collinearity sweep (configuration V, 2R geared arm).

The motor-side viscous coefficients of the benchmark arm are multiplied by FB in {1, 3, 10}
(1.5-7 % -> 15-70 % of the electrical damping) and the electrical time constant is set to
tau_e in {0.2, 2} ms. EM-DeLaN and QS-DeLaN are trained from voltages and motor encoders
(all resistances measured, gamma_1 = 1) and the identified back-EMF constants are compared
with the true ones. Also reported: the voltage-equivalent viscous coefficient
b_v = R D/(gamma Ke s^2) and the sum Ke + b_v, which is the combination that the voltage
equation fixes when the inductance term carries no information.

Usage:  python ke_friction_sweep.py CODE_DIR OUT_DIR [iters] [workers] [--smoke]
CODE_DIR must contain the benchmark's plant.py, rigid.py, emrhpn.py, ad.py, nets.py.
"""
import os, sys, json, time, itertools
import numpy as np
from multiprocessing import Pool

CODE, OUT = sys.argv[1], sys.argv[2]
ITERS = int(sys.argv[3]) if len(sys.argv) > 3 and not sys.argv[3].startswith("--") else 3000
WORKERS = int(sys.argv[4]) if len(sys.argv) > 4 and not sys.argv[4].startswith("--") else 16
SMOKE = "--smoke" in sys.argv
sys.path.insert(0, CODE)
os.makedirs(OUT, exist_ok=True)

FB = [1.0, 3.0, 10.0]
TAUE = [0.2, 2.0]
KINDS = ["EM", "QS"]
SEEDS = [1, 2, 3, 4, 5]
N_TRAJ, T_TRAJ, TS, W, H = 8, 10.0, 1e-3, 5, 10
if SMOKE:
    FB, TAUE, KINDS, SEEDS, ITERS, N_TRAJ, T_TRAJ = [10.0], [0.2], ["EM", "QS"], [1], 20, 2, 3.0


def job(args):
    fb, taue, kind, seed = args
    import plant as P
    from emrhpn import Data, EMModel, train
    tag = f"fb{fb:g}_te{taue:g}_{kind}_s{seed}"
    fn = os.path.join(OUT, tag + ".json")
    if os.path.exists(fn):
        return tag, "cached"
    t0 = time.time()
    pl = P.make_2r("gear", tau_e_ms=taue)
    pl.mot.b = pl.mot.b * fb
    m = pl.mot
    rng = np.random.default_rng([seed, 1])
    d = P.add_noise(P.simulate(pl, rng, N_TRAJ, T=T_TRAJ, Ts=TS), rng)
    data = Data(d, measured=True, w=W, h_I=H)
    n = d["n"]
    f = np.random.default_rng([seed, 2]).uniform(0.7, 1.3, (3, n))
    el_init = dict(R=m.R * f[0], L=m.L * f[1], Ke=m.Ke * f[2])
    model = EMModel(np.random.default_rng([seed, 3]), data, "delan", "V", 64, el_init, m.R,
                    np.ones(n, bool), np.array([False] + [True] * (n - 1)), qs=(kind == "QS"))
    train(model, data, np.random.default_rng([seed, 11]), iters=ITERS)
    e = model.el()
    s = data.s
    gam = np.exp(model.loggam.v)
    D = np.exp(model.logD.v)
    bv = e["R"] * D / (gam * e["Ke"] * s ** 2)
    elec = m.eta * m.Kt * m.Ke / m.R                       # electrical damping (motor side)
    true_sum = m.Ke + m.R * m.b / (m.eta * m.Kt)           # Ke + R b/(eta Kt): collinear combination
    gam_true = m.eta / m.eta[0]
    res = dict(fb=fb, tau_e_ms=taue, kind=kind, seed=seed, iters=ITERS,
               visc_over_elec=(m.b / elec).tolist(),
               Ke_true=m.Ke.tolist(), Ke=e["Ke"].tolist(),
               Ke_err_pct=(100 * (e["Ke"] / m.Ke - 1)).tolist(),
               bv=bv.tolist(), sum_hat=(e["Ke"] + bv * gam / gam_true).tolist(), sum_true=true_sum.tolist(),
               L_true=m.L.tolist(), L=e["L"].tolist(), gam=gam.tolist(), gam_true=gam_true.tolist(),
               time_s=time.time() - t0)
    json.dump(res, open(fn, "w"), indent=1)
    return tag, f"Ke err % {np.round(res['Ke_err_pct'], 2).tolist()}  ({res['time_s']:.0f} s)"


if __name__ == "__main__":
    jobs = list(itertools.product(FB, TAUE, KINDS, SEEDS))
    print(f"{len(jobs)} runs, {ITERS} iterations, {WORKERS} workers", flush=True)
    with Pool(WORKERS) as p:
        for tag, msg in p.imap_unordered(job, jobs):
            print(tag, msg, flush=True)
    # summary table
    rows = []
    for fb, taue, kind in itertools.product(FB, TAUE, KINDS):
        R = [json.load(open(os.path.join(OUT, f"fb{fb:g}_te{taue:g}_{kind}_s{s}.json"))) for s in SEEDS]
        ke = np.array([r["Ke_err_pct"] for r in R])
        rows.append(dict(fb=fb, tau_e_ms=taue, kind=kind, visc_over_elec=R[0]["visc_over_elec"],
                         Ke_err_mean=ke.mean(0).round(2).tolist(), Ke_err_sd=ke.std(0).round(2).tolist(),
                         Ke_err_absmean=float(np.abs(ke).mean())))
    json.dump(rows, open(os.path.join(OUT, "sweep_summary.json"), "w"), indent=1)
    print("\nfb  tau_e  model  visc/elec          Ke error % (mean +- sd over seeds)")
    for r in rows:
        print(f"{r['fb']:<4g}{r['tau_e_ms']:<7g}{r['kind']:<7s}{str(np.round(r['visc_over_elec'], 3).tolist()):<19s}"
              f"{r['Ke_err_mean']} +- {r['Ke_err_sd']}")
