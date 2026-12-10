"""EM-RHPN / EM-DeLaN in normalised motor coordinates, black-box baselines, training,
rollout evaluation and mechanical metrics.

Normalised motor coordinates x = (q - mu)/s use the mean and standard deviation of the
measured motor angles (no transmission knowledge). In these coordinates the model is

    M(x) xdd + c(x, xd) + g(x) + f(xd) = s * gam * Ke * i            (mechanics)
    L di/dt + R i + Ke s xd = v                                       (motor windings)

with relative torque gains gam (gam = 1 on one anchor joint per coupled group).
"""
import time
import numpy as np
import ad
from ad import Var
from nets import RHPNMech, DeLaNMech, MLP

COUL_W = 1.0  # Coulomb transition width of the learned friction law (rad/s at the motor)


def sg_weights(w, p, Ts):
    tau = (np.arange(-w, w + 1)) * Ts
    A = np.vander(tau, p + 1, increasing=True)
    C = np.linalg.pinv(A)
    fact = np.array([np.prod(np.arange(1, d + 1)) for d in range(p + 1)], float)
    return C * fact[:, None]


def sg(x, wts, w):
    """x: (T, K, n) -> (T, K, n) centred SG estimate (NaN at the edges)."""
    T, K, n = x.shape
    out = np.full_like(x, np.nan)
    acc = np.zeros((T, K - 2 * w, n))
    for m in range(2 * w + 1):
        acc += wts[m] * x[:, m:m + K - 2 * w]
    out[:, w:K - w] = acc
    return out


class Data:
    """Arrays for training (from measured signals) or evaluation (true signals)."""

    def __init__(self, d, mu=None, s=None, measured=True, w=10, h_I=10, chunk=40, p=3, exact=False):
        """exact=True (with measured=False and d['qd'], d['qdd'] present): use the exact simulated
        velocities and accelerations and the unfiltered current instead of Savitzky-Golay estimates
        (diagnostic for the bias study)."""
        sfx = "_m" if measured else ""
        q, i, v = d["q" + sfx], d["i" + sfx], d["v" + sfx]
        n, Ts = d["n"], d["Ts"]
        self.n, self.Ts, self.h, self.chunk = n, Ts, h_I, chunk
        self.mu = q.reshape(-1, n).mean(0) if mu is None else mu
        self.s = q.reshape(-1, n).std(0) if s is None else s
        x = (q - self.mu) / self.s
        W = sg_weights(w, p, Ts)
        if exact:
            X, XD, XDD = x, d["qd"] / self.s, d["qdd"] / self.s
        else:
            X, XD, XDD = sg(x, W[0], w), sg(x, W[1], w), sg(x, W[2], w)
        self.T, self.K = q.shape[0], q.shape[1]
        self.w = w
        # sample grid (valid interior samples)
        sl = slice(w, self.K - w)
        f = lambda a: a[:, sl].reshape(-1, n)
        self.x, self.xd, self.xdd = f(X), f(XD), f(XDD)
        # current smoothed with the same filter as the motor angles, so that both sides of the
        # mechanical residual have the same bandwidth
        self.i, self.v = (f(i) if exact else f(sg(i, W[0], w))), f(v)
        self.N = self.x.shape[0]
        # midpoint grid for black boxes (ZOH voltage v_k acts on [t_k, t_k+1))
        mid = lambda a: 0.5 * (a[:, w:self.K - w - 1] + a[:, w + 1:self.K - w])
        self.bx, self.bxd, self.bxdd = (mid(a).reshape(-1, n) for a in (X, XD, XDD))
        self.bi = mid(i).reshape(-1, n)
        self.bdi = ((i[:, w + 1:self.K - w] - i[:, w:self.K - w - 1]) / Ts).reshape(-1, n)
        self.bv = v[:, w:self.K - w - 1].reshape(-1, n)
        # integral windows (current-measured electrical residual)
        h = h_I
        csv = np.concatenate([np.zeros((self.T, 1, n)), np.cumsum(v[:, :-1] * Ts, 1)], 1)
        tr = 0.5 * Ts * (i[:, 1:] + i[:, :-1])
        csi = np.concatenate([np.zeros((self.T, 1, n)), np.cumsum(tr, 1)], 1)
        k0 = np.arange(0, self.K - h)
        self.Iv = (csv[:, k0 + h] - csv[:, k0]).reshape(-1, n)
        self.Ii = (csi[:, k0 + h] - csi[:, k0]).reshape(-1, n)
        self.dI = (i[:, k0 + h] - i[:, k0]).reshape(-1, n)
        self.dQ = (q[:, k0 + h] - q[:, k0]).reshape(-1, n)
        # full-grid arrays for voltage-only chunks
        self.X, self.XD, self.XDD, self.Q, self.V, self.CSV, self.CSI = X, XD, XDD, q, v, csv, csi
        self.Iv_std = self.Iv.std(0)

    def chunks(self, rng, nc):
        """nc random chunks of chunk+1 consecutive valid samples."""
        L = self.chunk
        tr = rng.integers(0, self.T, nc)
        st = rng.integers(self.w, self.K - self.w - L - 1, nc)
        idx = st[:, None] + np.arange(L + 1)[None]
        g = lambda A: A[tr[:, None], idx]
        return g(self.X), g(self.XD), g(self.XDD), g(self.Q), g(self.CSV), g(self.CSI)


# ---------------------------------------------------------------------------
class EMModel:
    """EM-RHPN (mech='rhpn') or EM-DeLaN (mech='delan'); sensing 'I' (current measured)
    or 'V' (voltage and encoders only)."""

    def __init__(self, rng, data, mech, sensing, size, el_init, R_meas, R_fixed, gam_free,
                 collocation=True, freq_init_scale=1.0, box=3.0, pointwise=False, qs=False):
        n = data.n
        self.pointwise = pointwise
        self.qs = qs   # quasi-static: inductance neglected, current algebraic
        self.n, self.sensing, self.mech_name = n, sensing, mech
        self.s = data.s
        self.R_fixed = np.asarray(R_fixed, bool)
        self.gam_free = np.asarray(gam_free, bool)
        self.collocation, self.box = collocation, box
        # torque-proxy scale and inertia offset beta (median LS slope of torque on xdd)
        if sensing == "I":
            i_proxy = data.i
        else:
            R0 = np.where(self.R_fixed, R_meas, el_init["R"])
            i_proxy = (data.v - el_init["Ke"] * self.s * data.xd) / R0
        tau = self.s * el_init["Ke"] * i_proxy
        slopes = [np.linalg.lstsq(np.c_[data.xdd[:, j], np.ones(data.N)], tau[:, j], rcond=None)[0][0]
                  for j in range(n)]
        beta = max(0.5 * float(np.median(slopes)), 1e-6)
        self.tau_s = tau.std(0)
        self.beta = beta
        if mech == "rhpn":
            self.mech = RHPNMech(rng, n, size, beta, self.tau_s, freq_init_scale)
        else:
            self.mech = DeLaNMech(rng, n, size, beta, self.tau_s)
        self.logR = ad.param(np.log(np.where(self.R_fixed, R_meas, el_init["R"])))
        self.logL = ad.param(np.log(el_init["L"]))
        self.logKe = ad.param(np.log(el_init["Ke"]))
        self.loggam = ad.param(np.zeros(n))
        self.logD = ad.param(np.log(0.02 * self.tau_s))
        self.logCc = ad.param(np.log(0.02 * self.tau_s))
        self.Iv_std = data.Iv_std

    def params(self):
        return self.mech.params() + [self.logR, self.logL, self.logKe, self.loggam, self.logD, self.logCc]

    def nparams(self):
        return self.mech.nparams() + 6 * self.n

    def _Lfac(self):
        return Var(np.zeros(self.n)) if self.qs else ad.exp(self.logL)

    def _masked(self):
        """Zero the gradients of fixed (measured / anchor) entries after backward."""
        if self.logR.g is not None:
            self.logR.g[self.R_fixed] = 0.0
        if self.loggam.g is not None:
            self.loggam.g[~self.gam_free] = 0.0

    # model pieces ----------------------------------------------------------
    def friction(self, xd):
        return ad.exp(self.logD) * xd + ad.exp(self.logCc) * np.tanh(self.s * xd / COUL_W)

    def inv(self, x, xd, xdd):
        M, c, g = self.mech.terms(x, xd)
        return ad.einsum("bij,bj->bi", M, xdd) + c + g + self.friction(xd)

    def gain(self, detach_ke):
        Ke = Var(np.exp(self.logKe.v)) if detach_ke else ad.exp(self.logKe)
        return ad.exp(self.loggam) * Ke * self.s          # torque per ampere in x-coordinates

    def pd_penalty(self, rng, nc=64):
        xc = rng.uniform(-self.box, self.box, (nc, self.n))
        lam = ad.lam_min(self.mech.M_only(xc))
        eps = 1e-2 * self.beta
        return ad.mean(ad.square(ad.relu(eps - lam))) * (1.0 / self.beta ** 2)

    # losses ----------------------------------------------------------------
    def loss(self, data, rng, Bm=256, Be=2048, nch=16):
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
        Iv = CSV[:, a_idx + h] - CSV[:, a_idx]
        dQ = Q[:, a_idx + h] - Q[:, a_idx]
        if self.sensing == "I" and self.pointwise:
            km = rng.integers(0, data.N, 256)
            th = self.inv(data.x[km], data.xd[km], data.xdd[km])
            Lm = ad.mean(ad.square((self.gain(detach_ke=True) * data.i[km] - th) / self.tau_s))
            ke = rng.integers(0, data.Iv.shape[0], Be)
            r = (data.Iv[ke] - ad.exp(self.logR) * data.Ii[ke] - self._Lfac() * data.dI[ke]
                 - ad.exp(self.logKe) * data.dQ[ke])
            Le = ad.mean(ad.square(r / self.Iv_std))
            L = Lm + Le
            info.update(Lm=float(Lm.v), Le=float(Le.v))
        elif self.sensing == "I":
            # window-integrated torque balance: both sides pass through the same moving integral
            Itau = ad.einsum("wl,cln->cwn", Smat, (tau_hat[:, 1:, :] + tau_hat[:, :-1, :]) * (0.5 * Ts))
            Ii_meas = CSI[:, a_idx + h] - CSI[:, a_idx]
            r_m = self.gain(detach_ke=True) * Ii_meas - Itau
            Lm = ad.mean(ad.square(r_m / (self.tau_s * h * Ts)))
            ke = rng.integers(0, data.Iv.shape[0], Be)
            r = (data.Iv[ke] - ad.exp(self.logR) * data.Ii[ke] - self._Lfac() * data.dI[ke]
                 - ad.exp(self.logKe) * data.dQ[ke])
            Le = ad.mean(ad.square(r / self.Iv_std))
            L = Lm + Le
            info.update(Lm=float(Lm.v), Le=float(Le.v))
        else:
            ihat = tau_hat / self.gain(detach_ke=False)
            Ii = ad.einsum("wl,cln->cwn", Smat, (ihat[:, 1:, :] + ihat[:, :-1, :]) * (0.5 * Ts))
            dI = ihat[:, h:, :] - ihat[:, :nw, :]
            r = Iv - ad.exp(self.logR) * Ii - self._Lfac() * dI - ad.exp(self.logKe) * dQ
            L = ad.mean(ad.square(r / self.Iv_std))
            info.update(Lv=float(L.v))
        if self.collocation:
            Lp = self.pd_penalty(rng)
            L = L + Lp
            info["Lpd"] = float(Lp.v)
        return L, info

    # simulation ------------------------------------------------------------
    def el(self):
        return dict(R=np.exp(self.logR.v), L=np.exp(self.logL.v), Ke=np.exp(self.logKe.v),
                    gam=np.exp(self.loggam.v))

    def forward(self, x, xd, u):
        with ad.no_grad():
            M, c, g = self.mech.terms(x, xd)
            rhs = u - c.v - g.v - self.friction(xd).v
            return np.linalg.solve(M.v, rhs[..., None])[..., 0]

    def init_current(self, x, xd, xdd, i_meas):
        if self.qs:
            return np.zeros_like(x)   # replaced by the algebraic current in the first step
        if self.sensing == "I":
            return i_meas
        with ad.no_grad():
            tau = self.inv(x, xd, xdd).v
        return tau / self.gain(True).v

    def step(self, z, v, h):
        """Strang splitting: exact current half-steps around an RK4 mechanical step
        (quasi-static model: algebraic current inside an RK4 step)."""
        n = self.n
        e = self.el()
        if self.qs:
            G = self.gain(True).v

            def fq(y):
                i = (v - e["Ke"] * self.s * y[:, n:]) / e["R"]
                return np.concatenate([y[:, n:], self.forward(y[:, :n], y[:, n:], G * i)], 1)
            y = z[:, :2 * n]
            k1 = fq(y); k2 = fq(y + .5 * h * k1); k3 = fq(y + .5 * h * k2); k4 = fq(y + h * k3)
            y = y + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
            return np.concatenate([y, (v - e["Ke"] * self.s * y[:, n:]) / e["R"]], 1)
        a = np.exp(-0.5 * h * e["R"] / e["L"])
        G = self.gain(True).v

        def cur(z):
            xd, i = z[:, n:2 * n], z[:, 2 * n:]
            iss = (v - e["Ke"] * self.s * xd) / e["R"]
            return np.concatenate([z[:, :2 * n], iss + (i - iss) * a], 1)

        def fm(y, i):
            return np.concatenate([y[:, n:], self.forward(y[:, :n], y[:, n:], G * i)], 1)
        z = cur(z)
        y, i = z[:, :2 * n], z[:, 2 * n:]
        k1 = fm(y, i); k2 = fm(y + .5 * h * k1, i); k3 = fm(y + .5 * h * k2, i); k4 = fm(y + h * k3, i)
        y = y + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        return cur(np.concatenate([y, i], 1))

    def M_eval(self, x):
        with ad.no_grad():
            return self.mech.M_only(x).v


class BlackBox:
    """MLP neural ODE. sensing 'I': (x, xd, i, v) -> (xdd, di); 'V': (x, xd, v) -> xdd."""

    def __init__(self, rng, data, sensing, hidden):
        n = data.n
        self.n, self.sensing = n, sensing
        self.sc = dict(xd=data.bxd.std(0), i=data.bi.std(0), v=data.bv.std(0),
                       xdd=data.bxdd.std(0), di=data.bdi.std(0))
        nin = 4 * n if sensing == "I" else 3 * n
        nout = 2 * n if sensing == "I" else n
        self.net = MLP(rng, [nin, hidden, hidden, hidden, nout])

    def params(self):
        return self.net.params()

    def nparams(self):
        return self.net.nparams()

    def _inp(self, x, xd, i, v):
        s = self.sc
        parts = [x, xd / s["xd"]] + ([i / s["i"]] if self.sensing == "I" else []) + [v / s["v"]]
        return np.concatenate(parts, 1)

    def loss(self, data, rng, Bm=256, **kw):
        k = rng.integers(0, data.bx.shape[0], Bm)
        out, _ = self.net(self._inp(data.bx[k], data.bxd[k], data.bi[k], data.bv[k]))
        tgt = data.bxdd[k] / self.sc["xdd"]
        if self.sensing == "I":
            tgt = np.concatenate([tgt, data.bdi[k] / self.sc["di"]], 1)
        L = ad.mean(ad.square(out - tgt))
        return L, {"L": float(L.v)}

    def _masked(self):
        pass

    def f(self, z, v):
        n = self.n
        i = z[:, 2 * n:] if self.sensing == "I" else None
        with ad.no_grad():
            o, _ = self.net(self._inp(z[:, :n], z[:, n:2 * n], i, v))
        o = o.v
        parts = [z[:, n:2 * n], o[:, :n] * self.sc["xdd"]]
        if self.sensing == "I":
            parts.append(o[:, n:] * self.sc["di"])
        return np.concatenate(parts, 1)

    def init_current(self, x, xd, xdd, i_meas):
        return i_meas

    def step(self, z, v, h):
        k1 = self.f(z, v); k2 = self.f(z + .5 * h * k1, v); k3 = self.f(z + .5 * h * k2, v); k4 = self.f(z + h * k3, v)
        return z + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)


# ---------------------------------------------------------------------------
def train(model, data, rng, iters=3000, lr=3e-3, lr_end=3e-5, log=0):
    opt = ad.Adam(model.params(), lr=lr)
    t0 = time.time()
    for it in range(iters):
        lr_t = lr_end + 0.5 * (lr - lr_end) * (1 + np.cos(np.pi * it / iters))
        L, info = model.loss(data, rng)
        L.backward()
        model._masked()
        opt.step(lr=lr_t, clip=10.0)
        if log and (it % log == 0 or it == iters - 1):
            print(it, {k: round(v, 5) for k, v in info.items()}, flush=True)
    return time.time() - t0


def rollout(model, d, mu, s, H=200, stride=100, nsub=4, w=10):
    """Open-loop voltage-driven rollouts from true (x, xd) on noise-free test data."""
    n, Ts = d["n"], d["Ts"]
    ev = Data(d, mu, s, measured=False, w=w)
    X, XD, XDD = ev.X, ev.XD, ev.XDD
    I, V = d["i"], d["v"]
    T_, K, _ = X.shape
    st = np.arange(ev.w, K - ev.w - H - 1, stride)
    tt = np.repeat(np.arange(T_), len(st)); ss = np.tile(st, T_)
    has_i = getattr(model, "sensing", "I") == "I" or isinstance(model, EMModel)
    z = [X[tt, ss], XD[tt, ss]]
    if has_i:
        z.append(model.init_current(X[tt, ss], XD[tt, ss], XDD[tt, ss], I[tt, ss]))
    z = np.concatenate(z, 1)
    h = Ts / nsub
    P = np.zeros((len(tt), H, 3 * n)); Tr = np.zeros_like(P)
    lim = np.concatenate([np.full(n, 50.0), 50 * np.abs(XD[:, ev.w:-ev.w]).reshape(-1, n).max(0),
                          50 * np.abs(I).reshape(-1, n).max(0)])[:z.shape[1]]
    div = np.zeros(len(tt), bool)
    for k in range(H):
        v = V[tt, ss + k]
        for _ in range(nsub):
            z = model.step(z, v, h)
            bad = ~np.all(np.isfinite(z), 1) | np.any(np.abs(z) > lim, 1)
            if bad.any():
                div |= bad
                z = np.where(np.isfinite(z), np.clip(z, -lim, lim), 0.0)
        P[:, k, :z.shape[1]] = z
        if not has_i:
            P[:, k, 2 * n:] = np.nan
        Tr[:, k] = np.concatenate([X[tt, ss + k + 1], XD[tt, ss + k + 1], I[tt, ss + k + 1]], 1)
    sd = Tr.reshape(-1, 3 * n).std(0)
    e = (P - Tr) / sd
    nr = lambda a, b: float(100 * np.sqrt(np.mean(e[:, :, a:b] ** 2)))
    return dict(nrmse_x=nr(0, n), nrmse_xd=nr(n, 2 * n),
                nrmse_i=nr(2 * n, 3 * n) if has_i else float("nan"),
                nrmse_i_joint=[float(100 * np.sqrt(np.mean(e[:, :, 2 * n + j] ** 2))) for j in range(n)] if has_i else None,
                diverged=float(div.mean()))


def mech_metrics(model, plant, d, mu, s, rng, nstates=256, npd=1000, box=3.0, anchor_idx=None):
    """Relative Frobenius inertia error against S M_q S / eta_anchor and % indefinite."""
    n = d["n"]
    q = d["q"].reshape(-1, n)
    q = q[rng.choice(len(q), nstates, replace=False)]
    x = (q - mu) / s
    Mt = np.einsum("i,bij,j->bij", s, plant.Mq(q), s)
    if anchor_idx is None:
        anchor_idx = np.zeros(n, int)
        for comp in plant.components:
            anchor_idx[comp] = comp[0]
    eta_ref = plant.mot.eta[np.asarray(anchor_idx)]
    Mt = Mt / eta_ref[None, :, None]
    Mh = model.M_eval(x)
    err = np.linalg.norm(Mh - Mt, axis=(1, 2)) / np.linalg.norm(Mt, axis=(1, 2))
    xc = rng.uniform(-box, box, (npd, n))
    lam = np.linalg.eigvalsh(model.M_eval(xc))[:, 0]
    return dict(M_err=float(err.mean()), indef=float(100 * np.mean(lam <= 0)))
