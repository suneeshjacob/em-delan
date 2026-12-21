"""Round 5 (second pre-submission review), SO-101 hardware data only; no new recordings.

E2  QS-DeLaN with a learnable first-order filter on the input voltage ("QSF"):
        tau_v dv_f/dt = v - v_f ,   i = (v_f - Ke S xd)/R ,   tau_v in (0, 40 ms), one per joint.
    The filter acts on the voltage alone; the back-EMF term is outside it, so the model is not EM-DeLaN
    (a lag on the quasi-static current would be). Training: the window integral of the winding equation with
    Int(v_f) = Int(v) - tau_v [v_f(b) - v_f(a)] (exact for a voltage held over each sample), v_f from the
    causal filter of the logged voltage (120 taps). Rollouts: v_f initialised by running the filter over the
    logged voltage of the segment up to the start of the window (past samples only).
E3  History-based network (NARX) on the hardware: xdd = f(x, xd, v, xd and v at m past samples, stride sp).
    Two settings, both reported (no selection on the test run): (m, sp) = (5, 1) -> 9.2 ms, (10, 2) -> 36.8 ms.
Also re-run with the same code: EM-DeLaN and QS-DeLaN with data-sheet (d) and calibrated (k) back-EMF constants.

Model names: EMd QSd QSFd EMk QSk QSFk H5 H10.  Train on runs 1-2, test on run 3, exactly as in so101_ident.py.
Usage: python round5.py DATA_DIR OUT_DIR SEED KINDS [iters]      e.g. python round5.py ../data ../results 1 QSFd,H5
"""
import os, sys, json, time
import numpy as np

DATA, OUT, SEED, KINDS = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4].split(",")
ITERS = int(sys.argv[5]) if len(sys.argv) > 5 else 3000
sys.argv = [sys.argv[0], DATA, OUT]           # so101_ident reads DATA and OUT from argv at import
import ad, emrhpn
from emrhpn import Data, EMModel, train
from nets import MLP
import so101_ident as S
from scipy.signal import savgol_filter

N, SG_W = S.N, S.SG_W
NTAP, TAU_MAX = 120, 0.040
os.makedirs(OUT, exist_ok=True)


# ----------------------------------------------------------------------------- E2: voltage-filter QS model
class QSFModel(S.FixedKe):
    def __init__(self, *a, tau0=5e-3, **k):
        super().__init__(*a, qs=True, **k)
        p0 = np.log(tau0 / (TAU_MAX - tau0))                 # tau_v = TAU_MAX * sigmoid(p)
        self.ptv = ad.param(np.full(self.n, p0))

    def params(self):
        return super().params() + [self.ptv]

    def nparams(self):
        return super().nparams() + self.n

    def tau_v(self):
        return TAU_MAX / (1 + np.exp(-self.ptv.v))

    def loss(self, data, rng, Bm=256, Be=2048, nch=16):
        L_ = data.chunk; Ts, h, n = data.Ts, data.h, self.n
        tr = rng.integers(0, data.T, nch)
        st = rng.integers(max(data.w, NTAP), data.K - data.w - L_ - 1, nch)
        idx = st[:, None] + np.arange(L_ + 1)[None]
        g = lambda A: A[tr[:, None], idx]
        X, XD, XDD, Q, CSV = g(data.X), g(data.XD), g(data.XDD), g(data.Q), g(data.CSV)
        m = np.arange(1, NTAP + 1)
        Vh = data.V[tr[:, None, None], idx[:, :, None] - m[None, None, :]]          # (nc, L+1, M, n): v_{k-m}
        tau = ad.sigmoid(self.ptv) * TAU_MAX
        inv = ad.div(1.0, tau)
        a = ad.exp(ad.mul(inv, -Ts))                                                 # (n,)
        W = ad.mul(ad.sub(1.0, a), ad.exp(ad.mul(inv, (-(m - 1) * Ts)[:, None])))    # (M, n): (1-a) a^(m-1)
        vf = ad.einsum("mn,clmn->cln", W, Vh)                                        # v_f at the chunk samples
        nc, Lp1, _ = X.shape
        tau_hat = self.inv(X.reshape(-1, n), XD.reshape(-1, n), XDD.reshape(-1, n))
        ihat = ad.reshape(tau_hat / self.gain(detach_ke=False), (nc, Lp1, n))
        nw = Lp1 - h; a_idx = np.arange(nw)
        trp = (ihat[:, 1:, :] + ihat[:, :-1, :]) * (0.5 * Ts)
        Smat = np.zeros((nw, Lp1 - 1))
        for k in range(nw):
            Smat[k, k:k + h] = 1.0
        Ii = ad.einsum("wl,cln->cwn", Smat, trp)
        Iv = CSV[:, a_idx + h] - CSV[:, a_idx]
        Ivf = Iv - ad.mul(tau, vf[:, h:, :] - vf[:, :nw, :])
        dQ = Q[:, a_idx + h] - Q[:, a_idx]
        r = Ivf - ad.exp(self.logR) * Ii - ad.exp(self.logKe) * dQ
        L = ad.mean(ad.square(r / self.Iv_std))
        info = dict(Lv=float(L.v))
        if self.collocation:
            Lp = self.pd_penalty(rng); L = L + Lp; info["Lpd"] = float(Lp.v)
        return L, info

    def step(self, z, v, h):
        """z = [x, xd, i, v_f]; exact filter half-steps around an RK4 mechanical step with v_f held."""
        n = self.n; e = self.el(); G = self.gain(True).v
        b = np.exp(-0.5 * h / self.tau_v())
        vf = v + (z[:, 3 * n:] - v) * b
        def fq(y):
            i = (vf - e["Ke"] * self.s * y[:, n:]) / e["R"]
            return np.concatenate([y[:, n:], self.forward(y[:, :n], y[:, n:], G * i)], 1)
        y = z[:, :2 * n]
        k1 = fq(y); k2 = fq(y + .5 * h * k1); k3 = fq(y + .5 * h * k2); k4 = fq(y + h * k3)
        y = y + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        vf = v + (vf - v) * b
        return np.concatenate([y, (vf - e["Ke"] * self.s * y[:, n:]) / e["R"], vf], 1)


def causal_vf(V, tau, Ts):
    """Exact ZOH first-order filter of the logged voltage over each segment, v_f(0) = v(0). V: (T, K, n)."""
    a = np.exp(-Ts / tau)
    out = np.empty_like(V); out[:, 0] = V[:, 0]
    for k in range(1, V.shape[1]):
        out[:, k] = a * out[:, k - 1] + (1 - a) * V[:, k - 1]
    return out


# ----------------------------------------------------------------------------- E3: history-based network
class HistBB:
    """NARX neural ODE: xdd_k = f(x_k, xd_k, v_k, xd_{k-j sp}, v_{k-j sp}, j = 1..m) (normalised inputs)."""
    def __init__(self, rng, data, hidden, m, sp):
        self.n, self.m, self.sp, self.lag = data.n, m, sp, m * sp
        self.sc = dict(xd=data.xd.std(0), v=data.v.std(0), xdd=data.xdd.std(0))
        self.net = MLP(rng, [N * (3 + 2 * m), hidden, hidden, hidden, N])

    def params(self): return self.net.params()
    def nparams(self): return self.net.nparams()
    def _masked(self): pass

    def _inp(self, x, xd, v, hxd, hv):
        s = self.sc
        return np.concatenate([x, xd / s["xd"], v / s["v"], (hxd / s["xd"]).reshape(len(x), -1),
                               (hv / s["v"]).reshape(len(x), -1)], 1)

    def loss(self, data, rng, Bm=256, **kw):
        tr = rng.integers(0, data.T, Bm)
        k = rng.integers(data.w + self.lag, data.K - data.w, Bm)
        lags = self.sp * np.arange(1, self.m + 1)
        hxd = data.XD[tr[:, None], k[:, None] - lags[None]]
        hv = data.V[tr[:, None], k[:, None] - lags[None]]
        out, _ = self.net(self._inp(data.X[tr, k], data.XD[tr, k], data.V[tr, k], hxd, hv))
        L = ad.mean(ad.square(out - data.XDD[tr, k] / self.sc["xdd"]))
        return L, {"L": float(L.v)}

    def f(self, y, v, hxd, hv):
        with ad.no_grad():
            o, _ = self.net(self._inp(y[:, :N], y[:, N:], v, hxd, hv))
        return np.concatenate([y[:, N:], o.v * self.sc["xdd"]], 1)


# ----------------------------------------------------------------------------- evaluation (as so101_ident.evaluate)
def evaluate(model, kind, r, mu, s, H=110, stride=55, nsub=4):
    Ts = r["Ts"]
    x = (r["q"] - mu) / s
    X = savgol_filter(x, 2 * SG_W + 1, 3, axis=1)
    XD = savgol_filter(x, 2 * SG_W + 1, 3, deriv=1, delta=Ts, axis=1)
    XDD = savgol_filter(x, 2 * SG_W + 1, 3, deriv=2, delta=Ts, axis=1)
    V, D, IS = r["v"], r["duty"], r["isup"]
    T_, K, _ = x.shape
    st = np.arange(SG_W, K - SG_W - H - 1, stride)           # same windows for every model
    tt = np.repeat(np.arange(T_), len(st)); ss = np.tile(st, T_)
    h = Ts / nsub
    lim = 50 * np.abs(XD).reshape(-1, N).max(0)
    Pv = np.zeros((len(tt), H, N)); Pi = np.full_like(Pv, np.nan)
    Tv = np.zeros_like(Pv); Ti = np.zeros_like(Pv); Dd = np.zeros_like(Pv)
    div = np.zeros(len(tt), bool)
    if kind == "HIST":
        lags = model.sp * np.arange(1, model.m + 1)
        y = np.concatenate([X[tt, ss], XD[tt, ss]], 1)
        Bv = np.zeros((H + 1, len(tt), N))                     # predicted velocities at the sample times
        ar = np.arange(len(tt))
        for k in range(H):
            kk = ss + k
            v = V[tt, kk]
            past = kk[:, None] - lags[None]                   # (B, m)
            hxd = XD[tt[:, None], np.maximum(past, 0)]         # measured before the start of the window
            use = past >= ss[:, None]
            Bv[k] = y[:, N:]
            pred = Bv[np.clip(past - ss[:, None], 0, H), ar[:, None]]
            hxd = np.where(use[..., None], pred, hxd)
            hv = V[tt[:, None], np.maximum(past, 0)]
            for _ in range(nsub):
                k1 = model.f(y, v, hxd, hv); k2 = model.f(y + .5 * h * k1, v, hxd, hv)
                k3 = model.f(y + .5 * h * k2, v, hxd, hv); k4 = model.f(y + h * k3, v, hxd, hv)
                y = y + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
                bad = ~np.all(np.isfinite(y), 1) | np.any(np.abs(y[:, N:]) > lim, 1)
                if bad.any():
                    div |= bad; y = np.where(np.isfinite(y), y, 0.0); y[:, N:] = np.clip(y[:, N:], -lim, lim)
            Pv[:, k] = y[:, N:]; Tv[:, k] = XD[tt, ss + k + 1]
    else:
        if kind == "QS":
            e = model.el()
            z = np.concatenate([X[tt, ss], XD[tt, ss], (V[tt, ss] - e["Ke"] * model.s * XD[tt, ss]) / e["R"]], 1)
        elif kind == "QSF":
            e = model.el()
            VF = causal_vf(V, model.tau_v(), Ts)
            vf0 = VF[tt, ss]
            z = np.concatenate([X[tt, ss], XD[tt, ss], (vf0 - e["Ke"] * model.s * XD[tt, ss]) / e["R"], vf0], 1)
        else:
            z = np.concatenate([X[tt, ss], XD[tt, ss], model.init_current(X[tt, ss], XD[tt, ss], XDD[tt, ss], None)], 1)
        for k in range(H):
            v = V[tt, ss + k]
            for _ in range(nsub):
                z = model.step(z, v, h)
                bad = ~np.all(np.isfinite(z), 1) | np.any(np.abs(z[:, N:2 * N]) > lim, 1)
                if bad.any():
                    div |= bad; z = np.where(np.isfinite(z), z, 0.0); z[:, N:2 * N] = np.clip(z[:, N:2 * N], -lim, lim)
            Pv[:, k], Pi[:, k] = z[:, N:2 * N], z[:, 2 * N:3 * N]
            Tv[:, k] = XD[tt, ss + k + 1]
            Ti[:, k], Dd[:, k] = IS[tt, ss + k + 1], D[tt, ss + k + 1]
    nr = lambda P, T: [float(100 * np.sqrt(np.mean((P[..., j] - T[..., j]) ** 2)) / T[..., j].std()) for j in range(N)]
    res = dict(nrmse_xd=nr(Pv, Tv), diverged=float(div.mean()), windows=int(len(tt)))
    if kind != "HIST":
        Psup = np.abs(Dd) * np.abs(Pi)
        res["nrmse_isup"] = nr(Psup, Ti)
        res["corr_isup"] = [float(np.corrcoef(Psup[..., j].ravel(), Ti[..., j].ravel())[0, 1]) for j in range(N)]
    return res


if __name__ == "__main__":
    tr = S.concat(S.load_run("excite_s1"), S.load_run("excite_s2"))
    te = S.load_run("excite_s3")
    data = Data(S.as_data_dict(tr), measured=True, w=SG_W, h_I=S.H_WIN)
    mu, s = data.mu, data.s
    el_init = dict(R=S.R_MEAS.copy(), L=np.full(N, 1e-3), Ke=np.full(N, 1.5))
    R_fixed = np.ones(N, bool); gam_free = np.array([False, True, True, True, True])
    out = dict(config=dict(iters=ITERS, seed=SEED, ntap=NTAP, tau_max=TAU_MAX))
    fn = os.path.join(OUT, f"round5_s{SEED}_it{ITERS}_{'_'.join(KINDS)}.json")
    for kind in KINDS:
        t0 = time.time()
        rng = np.random.default_rng([SEED, 3])
        if kind.startswith("H"):
            m, sp = {"H5": (5, 1), "H10": (10, 2)}[kind]
            model = HistBB(rng, data, 96, m, sp)
            train(model, data, np.random.default_rng([SEED, 11]), iters=4 * ITERS)
            ek = "HIST"
        else:
            base, src = kind[:-1], kind[-1]
            eli = dict(el_init, Ke=S.KE_FIX[src].copy())
            if base == "QSF":
                model = QSFModel(rng, data, "delan", "V", 96, eli, S.R_MEAS, R_fixed, gam_free)
            else:
                model = S.FixedKe(rng, data, "delan", "V", 96, eli, S.R_MEAS, R_fixed, gam_free, qs=(base == "QS"))
            train(model, data, np.random.default_rng([SEED, 11]), iters=ITERS)
            ek = base
        r = dict(short=evaluate(model, ek, te, mu, s), long=evaluate(model, ek, te, mu, s, H=545, stride=270),
                 nparams=int(model.nparams()), train_time_s=time.time() - t0)
        if ek == "QSF":
            r["tau_v_ms"] = (1e3 * model.tau_v()).tolist()
        if ek in ("EM", "QS", "QSF"):
            e = model.el(); r["L"] = e["L"].tolist(); r["gam"] = e["gam"].tolist()
        out[kind] = r
        print(kind, json.dumps(dict(v02=np.round(np.mean(r["short"]["nrmse_xd"]), 2), v1=np.round(np.mean(r["long"]["nrmse_xd"]), 2),
                                    i1=np.round(np.mean(r["long"].get("nrmse_isup", [np.nan])), 2), extra=r.get("tau_v_ms"))), flush=True)
        json.dump(out, open(fn, "w"), indent=1, default=float)
