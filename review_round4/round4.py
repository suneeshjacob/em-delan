"""Round 4 (response to the pre-submission review).

Task A  loss-scaling hypothesis for the 3R gain bias (configuration I):
        original torque-domain mechanical residual  r_m = G*Int(i_meas) - Int(tau_hat)       (residual 'torque')
        current-domain residual                      r_i = Int(i_meas) - Int(tau_hat)/G       (residual 'current'),
        normalised by the std of Int(i_meas); it is invariant to a common scaling of a weakly coupled group's
        inertia and gains, whereas the torque-domain loss scales with d^2.
Task B  longer horizons (0.2 s, 1 s, whole 5-s test trajectories) and causal initialisation (one-sided
        Savitzky-Golay estimates from noisy encoder samples) for EM-DeLaN, QS-DeLaN, the black box and
Task C  a history-based neural baseline (NARX: velocities and voltages of the last m samples as inputs).

Usage:  python round4.py CODE_DIR OUT_DIR TASK [workers] [--smoke]      TASK in {A, BC, all}
CODE_DIR is the folder with exp.py, emrhpn.py, plant.py, rigid.py, nets.py, ad.py.
"""
import os, sys, json, time, itertools
import numpy as np
from multiprocessing import Pool

CODE, OUT, TASK = sys.argv[1], sys.argv[2], sys.argv[3]
WORKERS = int(sys.argv[4]) if len(sys.argv) > 4 and not sys.argv[4].startswith("--") else 16
SMOKE = "--smoke" in sys.argv
sys.path.insert(0, CODE)
os.makedirs(OUT, exist_ok=True)

import ad
import emrhpn
from emrhpn import Data, EMModel, BlackBox, train, mech_metrics
from nets import MLP
import exp
from exp import SIZE, N_TRAIN, T_TRAIN, sim_cached, test_sets, anchors, anchor_index
from plant import SYSTEMS, add_noise

ITERS = 30 if SMOKE else 3000


# ---------------------------------------------------------------- Task A: current-domain residual
class EMModelCD(EMModel):
    """EM-DeLaN with the window-integrated mechanical residual in the current domain (configuration I)."""

    def loss(self, data, rng, Bm=256, Be=2048, nch=16):
        if self.sensing != "I" or self.pointwise:
            return super().loss(data, rng, Bm, Be, nch)
        info = {}
        X, XD, XDD, Q, CSV, CSI = data.chunks(rng, nch)
        nc, Lp1, n = X.shape
        h, Ts = data.h, data.Ts
        nw = Lp1 - h
        a_idx = np.arange(nw)
        Smat = np.zeros((nw, Lp1 - 1))
        for k in range(nw):
            Smat[k, k:k + h] = 1.0
        tau_hat = ad.reshape(self.inv(X.reshape(-1, n), XD.reshape(-1, n), XDD.reshape(-1, n)), (nc, Lp1, n))
        Itau = ad.einsum("wl,cln->cwn", Smat, (tau_hat[:, 1:, :] + tau_hat[:, :-1, :]) * (0.5 * Ts))
        Ii_meas = CSI[:, a_idx + h] - CSI[:, a_idx]
        r_i = Ii_meas - Itau / self.gain(detach_ke=True)
        Lm = ad.mean(ad.square(r_i / self.Ii_std))
        ke = rng.integers(0, data.Iv.shape[0], Be)
        r = (data.Iv[ke] - ad.exp(self.logR) * data.Ii[ke] - self._Lfac() * data.dI[ke]
             - ad.exp(self.logKe) * data.dQ[ke])
        Le = ad.mean(ad.square(r / self.Iv_std))
        L = Lm + Le
        info.update(Lm=float(Lm.v), Le=float(Le.v))
        if self.collocation:
            Lp = self.pd_penalty(rng)
            L = L + Lp
            info["Lpd"] = float(Lp.v)
        return L, info


# ---------------------------------------------------------------- Task C: history-based baseline
class HistBB:
    """NARX-type neural ODE (configuration V): xdd_k = f(x_k, xd_k, v_k, xd_{k-j*sp}, v_{k-j*sp}, j=1..m)."""
    sensing = "V"

    def __init__(self, rng, data, hidden, m=5, sp=2):
        n = data.n
        self.n, self.m, self.sp = n, m, sp
        self.lag = m * sp
        self.sc = dict(xd=data.xd.std(0), v=data.v.std(0), xdd=data.xdd.std(0))
        self.net = MLP(rng, [n * (3 + 2 * m), hidden, hidden, hidden, n])
        self.data = data

    def params(self):
        return self.net.params()

    def nparams(self):
        return self.net.nparams()

    def _masked(self):
        pass

    def _inp(self, x, xd, v, hxd, hv):
        s = self.sc
        return np.concatenate([x, xd / s["xd"], v / s["v"], (hxd / s["xd"]).reshape(len(x), -1),
                               (hv / s["v"]).reshape(len(x), -1)], 1)

    def loss(self, data, rng, Bm=256, **kw):
        T_, K_, n = data.X.shape
        tr = rng.integers(0, T_, Bm)
        k = rng.integers(data.w + self.lag, K_ - data.w, Bm)
        lags = self.sp * np.arange(1, self.m + 1)
        hxd = data.XD[tr[:, None], k[:, None] - lags[None]]          # (B, m, n)
        hv = data.V[tr[:, None], k[:, None] - lags[None]]
        out, _ = self.net(self._inp(data.X[tr, k], data.XD[tr, k], data.V[tr, k], hxd, hv))
        L = ad.mean(ad.square(out - data.XDD[tr, k] / self.sc["xdd"]))
        return L, {"L": float(L.v)}

    def f(self, y, v, hxd, hv):
        n = self.n
        with ad.no_grad():
            o, _ = self.net(self._inp(y[:, :n], y[:, n:], v, hxd, hv))
        return np.concatenate([y[:, n:], o.v * self.sc["xdd"]], 1)


# ---------------------------------------------------------------- causal derivative estimates
def endpoint_weights(L, p, Ts):
    """One-sided Savitzky-Golay weights: value, first and second derivative at the newest of L samples."""
    t = (np.arange(L) - (L - 1)) * Ts
    V = np.vander(t, p + 1, increasing=True)
    P = np.linalg.pinv(V)
    return P[0], P[1], 2 * P[2]


def causal_filter(x, W):
    """x (T, K, n) -> estimates at every sample from the L preceding samples (NaN for the first L-1)."""
    L = len(W)
    out = np.full_like(x, np.nan)
    for k in range(L - 1, x.shape[1]):
        out[:, k] = np.einsum("l,tln->tn", W, x[:, k - L + 1:k + 1])
    return out


# ---------------------------------------------------------------- evaluation
def rollout2(model, d, mu, s, H, stride, init="centred", sg_w=5, nsub=4, q_abs=5e-4, seed=0):
    """Open-loop voltage-driven rollouts. init='centred': initial state from centred SG estimates of the true
    (noise-free) angles, as in the paper; init='causal': one-sided SG estimates from noisy angles (past samples
    only). Errors are against the true trajectories, normalised as in emrhpn.rollout."""
    n, Ts = d["n"], d["Ts"]
    ev = Data(d, mu, s, measured=False, w=sg_w)
    Xt, XDt = ev.X, ev.XD
    I, V = d["i"], d["v"]
    T_, K, _ = Xt.shape
    if init == "centred":
        X0, XD0, XDD0 = ev.X, ev.XD, ev.XDD
        k_first = sg_w
    else:
        qn = d["q"] + q_abs * np.random.default_rng([seed, 21]).standard_normal(d["q"].shape)
        x = (qn - mu) / s
        W0, W1, W2 = endpoint_weights(2 * sg_w + 1, 3, Ts)
        X0, XD0, XDD0 = causal_filter(x, W0), causal_filter(x, W1), causal_filter(x, W2)
        k_first = 2 * sg_w
    lag = getattr(model, "lag", 0)
    k_first += lag
    st = np.arange(k_first, K - sg_w - H - 1, stride)
    if len(st) == 0:
        return None
    tt = np.repeat(np.arange(T_), len(st)); ss = np.tile(st, T_)
    B = len(tt)
    is_em = isinstance(model, EMModel)
    is_hist = isinstance(model, HistBB)
    z = np.concatenate([X0[tt, ss], XD0[tt, ss]], 1)
    if is_em:
        z = np.concatenate([z, model.init_current(X0[tt, ss], XD0[tt, ss], XDD0[tt, ss], None)], 1)
    if is_hist:   # history buffer of velocities (estimated) and voltages (logged), newest last
        hxd = np.stack([XD0[tt, ss - j] for j in range(lag, 0, -1)], 1)
        hv = np.stack([V[tt, ss - j] for j in range(lag, 0, -1)], 1)
    h = Ts / nsub
    P = np.zeros((B, H, 3 * n)); Tr = np.zeros_like(P)
    lim = np.concatenate([np.full(n, 50.0), 50 * np.abs(XDt[:, sg_w:-sg_w]).reshape(-1, n).max(0),
                          50 * np.abs(I).reshape(-1, n).max(0)])[:z.shape[1]]
    div = np.zeros(B, bool)
    sel = model.sp * np.arange(1, model.m + 1) if is_hist else None
    for k in range(H):
        v = V[tt, ss + k]
        if is_hist:
            hx_s, hv_s = hxd[:, -sel], hv[:, -sel]
            for _ in range(nsub):
                k1 = model.f(z, v, hx_s, hv_s); k2 = model.f(z + .5 * h * k1, v, hx_s, hv_s)
                k3 = model.f(z + .5 * h * k2, v, hx_s, hv_s); k4 = model.f(z + h * k3, v, hx_s, hv_s)
                z = z + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
                bad = ~np.all(np.isfinite(z), 1) | np.any(np.abs(z) > lim, 1)
                if bad.any():
                    div |= bad; z = np.where(np.isfinite(z), np.clip(z, -lim, lim), 0.0)
            hxd = np.concatenate([hxd[:, 1:], z[:, None, n:2 * n]], 1)
            hv = np.concatenate([hv[:, 1:], v[:, None]], 1)
        else:
            for _ in range(nsub):
                z = model.step(z, v, h)
                bad = ~np.all(np.isfinite(z), 1) | np.any(np.abs(z) > lim, 1)
                if bad.any():
                    div |= bad; z = np.where(np.isfinite(z), np.clip(z, -lim, lim), 0.0)
        P[:, k, :z.shape[1]] = z
        if z.shape[1] < 3 * n:
            P[:, k, 2 * n:] = np.nan
        Tr[:, k] = np.concatenate([Xt[tt, ss + k + 1], XDt[tt, ss + k + 1], I[tt, ss + k + 1]], 1)
    sd = Tr.reshape(-1, 3 * n).std(0)
    e = (P - Tr) / sd
    nr = lambda a, b: float(100 * np.sqrt(np.nanmean(e[:, :, a:b] ** 2))) if np.isfinite(e[:, :, a:b]).any() else None
    return dict(nrmse_x=nr(0, n), nrmse_xd=nr(n, 2 * n), nrmse_i=nr(2 * n, 3 * n), diverged=float(div.mean()),
                windows=int(B), H=int(H))


def build_and_train(system, trans, method, sensing, seed, iters, residual="torque", q_abs=5e-4, i_rel=0.01,
                    tau_e_ms=2.0, h_I=10, sg_w=5):
    """Same data, initialisation and anchoring as exp.run, returning the trained model."""
    plant = SYSTEMS[system](trans, tau_e_ms)
    raw = sim_cached(system, trans, seed, "train", N_TRAIN, T_TRAIN, tau_e_ms=tau_e_ms)
    meas = add_noise(raw, np.random.default_rng([seed, 7]), q_abs=q_abs, i_rel=i_rel)
    data = Data(meas, measured=True, h_I=h_I, w=sg_w)
    rng = np.random.default_rng([seed, 3])
    m = plant.mot
    fac = lambda: np.exp(rng.uniform(-np.log(2), np.log(2), plant.n))
    el_init = dict(R=m.R * fac(), L=m.L * fac(), Ke=m.Ke * fac())
    R_meas = m.R * (1 + 0.01 * rng.standard_normal(plant.n))
    aidx = anchor_index(plant)
    if method == "BB":
        model = BlackBox(rng, data, sensing, SIZE[("bb", system)]); it = 4 * iters
    elif method == "HIST":
        model = HistBB(rng, data, SIZE[("bb", system)]); it = 4 * iters
    else:
        R_fixed, gam_free = anchors(plant, sensing, "all", True)
        cls = EMModelCD if residual == "current" else EMModel
        model = cls(rng, data, "delan", sensing, SIZE[("delan", system)], el_init, R_meas, R_fixed, gam_free,
                    collocation=True, freq_init_scale=0.5, qs=(method == "QS-DeLaN"))
        if residual == "current":
            Ii = data.Ii.reshape(-1, plant.n)
            model.Ii_std = Ii.std(0)
        it = iters
    t = train(model, data, np.random.default_rng([seed, 11]), iters=it)
    return model, data, plant, aidx, t


# ---------------------------------------------------------------- jobs
def job_A(args):
    residual, iters, seed = args
    fn = os.path.join(OUT, f"A_{residual}_it{iters}_s{seed}.json")
    if os.path.exists(fn):
        return fn, "cached"
    t0 = time.time()
    model, data, plant, aidx, ttrain = build_and_train("3R", "coupled", "EM-DeLaN", "I", seed, iters, residual)
    ts = test_sets("3R", "coupled")
    out = dict(task="A", residual=residual, iters=iters, seed=seed, train_time=ttrain)
    out["roll_id"] = emrhpn.rollout(model, ts["id"], data.mu, data.s, w=5)
    out["mech"] = mech_metrics(model, plant, ts["id"], data.mu, data.s, np.random.default_rng(5), anchor_idx=aidx)
    m = plant.mot
    out["gam_true"] = (m.eta / m.eta[aidx]).tolist()
    out["el_est"] = {k: np.asarray(v).tolist() for k, v in model.el().items()}
    frng = np.random.default_rng([seed, 99])
    with ad.no_grad():
        Ls = [model.loss(data, frng)[1] for _ in range(50)]
    out["final_loss_terms"] = {k: float(np.mean([l[k] for l in Ls])) for k in Ls[0]}
    out["time"] = time.time() - t0
    json.dump(out, open(fn, "w"), indent=1, default=float)
    g = np.array(out["el_est"]["gam"]) / np.array(out["gam_true"]) - 1
    return fn, f"gain err % {np.round(100 * g, 1).tolist()} vel {out['roll_id']['nrmse_xd']:.2f} ({out['time']:.0f} s)"


def job_BC(args):
    system, trans, method, seed = args
    fn = os.path.join(OUT, f"BC_{system}_{trans}_{method}_s{seed}.json")
    if os.path.exists(fn):
        return fn, "cached"
    t0 = time.time()
    model, data, plant, aidx, ttrain = build_and_train(system, trans, method, "V", seed, ITERS)
    d = test_sets(system, trans)["id"]
    K = d["q"].shape[1]
    out = dict(task="BC", system=system, trans=trans, method=method, seed=seed, train_time=ttrain,
               nparams=model.nparams())
    for init in ("centred", "causal"):
        for name, H, stride in (("0.2s", 200, 100), ("1s", 1000, 500), ("full", K - 40, K)):
            out[f"{init}_{name}"] = rollout2(model, d, data.mu, data.s, H, stride, init=init, seed=seed)
    out["time"] = time.time() - t0
    json.dump(out, open(fn, "w"), indent=1, default=float)
    return fn, f"xd 0.2s {out['centred_0.2s']['nrmse_xd']:.2f}/{out['causal_0.2s']['nrmse_xd']:.2f} " \
               f"1s {out['centred_1s']['nrmse_xd']:.2f} full {out['centred_full']['nrmse_xd']:.2f} ({out['time']:.0f} s)"


def run(fn, jobs):
    print(f"{len(jobs)} jobs, {WORKERS} workers", flush=True)
    with Pool(WORKERS) as p:
        for name, msg in p.imap_unordered(fn, jobs):
            print(os.path.basename(name), msg, flush=True)


if __name__ == "__main__":
    if SMOKE:
        jobsA = [("torque", 30, 1), ("current", 30, 1)]
        jobsBC = [("2R", "gear", mth, 1) for mth in ("EM-DeLaN", "QS-DeLaN", "BB", "HIST")]
    else:
        jobsA = list(itertools.product(["torque", "current"], [3000, 10000], range(1, 11)))
        jobsBC = list(itertools.product(["2R", "3R"], ["gear", "coupled"], ["EM-DeLaN", "QS-DeLaN", "BB", "HIST"],
                                        range(1, 6)))
    # longest jobs first
    jobsA.sort(key=lambda j: -j[1])
    jobsBC.sort(key=lambda j: (j[0] != "3R", j[2] not in ("EM-DeLaN", "QS-DeLaN")))
    if TASK in ("A", "all"):
        run(job_A, jobsA)
    if TASK in ("BC", "all"):
        run(job_BC, jobsBC)
