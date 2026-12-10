"""Applications of models identified from motor voltages and encoders only (configuration V):
(1) voltage feedforward control, (2) sensorless current and external-torque estimation,
(3) online winding-resistance tracking under thermal drift.

Usage: python applications.py SYSTEM TRANS SEED       -> app_results/SYSTEM_TRANS_SEED.json
The identified models are exactly those of the main benchmark (same seeds and settings).
"""
import os, sys, json, time
import numpy as np
import ad
from plant import SYSTEMS, reference, multisine, add_noise
from exp import sim_cached, anchors, N_TRAIN, T_TRAIN, SIZE
from emrhpn import Data, EMModel, train, sg, sg_weights

ROOT = os.path.dirname(os.path.abspath(__file__))
MODELS = os.path.join(ROOT, "models"); APP = os.path.join(ROOT, "app_results")
os.makedirs(MODELS, exist_ok=True); os.makedirs(APP, exist_ok=True)
Ts = 1e-3
ALPHA_CU = 0.00393     # temperature coefficient of copper resistance (1/K)


# ---------------------------------------------------------------------------
# identified models (voltage and encoders only)
# ---------------------------------------------------------------------------
def build(system, trans, seed, qs, data, plant):
    rng = np.random.default_rng([seed, 3]); m = plant.mot
    fac = lambda: np.exp(rng.uniform(-np.log(2), np.log(2), plant.n))
    el_init = dict(R=m.R * fac(), L=m.L * fac(), Ke=m.Ke * fac())
    R_meas = m.R * (1 + 0.01 * rng.standard_normal(plant.n))
    R_fixed, gam_free = anchors(plant, "V", "all", True)
    return EMModel(rng, data, "delan", "V", SIZE[("delan", system)], el_init, R_meas, R_fixed, gam_free,
                   freq_init_scale=0.5, qs=qs)


def get_models(system, trans, seed):
    plant = SYSTEMS[system](trans)
    raw = sim_cached(system, trans, seed, "train", N_TRAIN, T_TRAIN)
    meas = add_noise(raw, np.random.default_rng([seed, 7]))
    data = Data(meas, measured=True, w=5)
    out = dict(plant=plant, data=data, raw=raw)
    for name, qs in (("em", False), ("qs", True)):
        path = os.path.join(MODELS, f"{system}_{trans}_{seed}_{name}.npz")
        model = build(system, trans, seed, qs, data, plant)
        if os.path.exists(path):
            z = np.load(path)
            for k, p in enumerate(model.params()):
                p.v[...] = z[f"p{k}"]
        else:
            train(model, data, np.random.default_rng([seed, 11]), iters=3000)
            tmp = path + ".tmp.npz"
            np.savez(tmp, **{f"p{k}": p.v for k, p in enumerate(model.params())})
            os.replace(tmp, path)
        out[name] = model
    return out


# ---------------------------------------------------------------------------
# generic closed-loop simulation with sensors
# ---------------------------------------------------------------------------
class VelFilter:
    """Causal velocity estimate: backward difference + first-order low-pass (time constant tf)."""

    def __init__(self, q0, tf=2e-3):
        self.q_prev = q0.copy(); self.v = np.zeros_like(q0); self.a = Ts / (tf + Ts)

    def __call__(self, q):
        raw = (q - self.q_prev) / Ts
        self.q_prev = q.copy()
        self.v = self.v + self.a * (raw - self.v)
        return self.v


def run_loop(plant, x0, K, controller, rng, ext=None, Rscale=None, q_abs=5e-4, v_rel=0.005, v_std=None):
    """Simulate K steps at Ts. controller(k, q_m, qd_est) -> voltage (B,n). ext(k)->(B,n) motor-side
    external torque; Rscale(k)->(n,) resistance factor. Returns recorded arrays (B, K+1, n)."""
    n, m = plant.n, plant.mot
    sub = int(np.ceil(Ts / min(Ts / 4, 0.4 * float(np.min(m.L / m.R)))))
    h = Ts / sub
    x = x0.copy(); B = x.shape[0]
    rec = {k: np.zeros((B, K + 1, n)) for k in ("q", "qd", "i", "v", "q_m", "v_m", "qd_est", "ext")}
    vf = None
    for k in range(K + 1):
        q, qd = x[:, :n], x[:, n:2 * n]
        q_m = q + q_abs * rng.standard_normal(q.shape)
        if vf is None:
            vf = VelFilter(q_m); vf.v = qd.copy()
        qd_est = vf(q_m)
        v = np.clip(controller(k, q_m, qd_est), -m.Vmax, m.Vmax)
        te = np.zeros((B, n)) if ext is None else ext(k)
        rs = 1.0 if Rscale is None else Rscale(k)
        for key, val in (("q", q), ("qd", qd), ("i", x[:, 2 * n:]), ("v", v), ("q_m", q_m), ("qd_est", qd_est), ("ext", te)):
            rec[key][:, k] = val
        vs = v_std if v_std is not None else np.ones(n)
        rec["v_m"][:, k] = v + v_rel * vs * rng.standard_normal(v.shape)
        if k == K:
            break
        for _ in range(sub):
            def f(xx):
                return plant.deriv(xx, v, Rscale=rs, tau_ext=te)[0]
            k1 = f(x); k2 = f(x + .5 * h * k1); k3 = f(x + .5 * h * k2); k4 = f(x + h * k3)
            x = x + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    return rec


def model_inv(model, x, xd, xdd):
    with ad.no_grad():
        return model.inv(x, xd, xdd).v


def Mdot_xd(model, x, xd, eps=1e-5):
    with ad.no_grad():
        Mp = model.mech.M_only(x + eps * xd).v; Mm = model.mech.M_only(x - eps * xd).v
    return np.einsum("bij,bj->bi", (Mp - Mm) / (2 * eps), xd)


# ---------------------------------------------------------------------------
# (1) control
# ---------------------------------------------------------------------------
def desired(rng, n, T, amp=1.6, fmin=0.2, fmax=2.0):
    t = np.arange(int(round(T / Ts)) + 1) * Ts
    X = np.zeros((len(t), n)); D = [np.zeros_like(X) for _ in range(3)]
    for j in range(n):
        f = rng.uniform(fmin, fmax, 4); ph = rng.uniform(0, 2 * np.pi, 4)
        a = rng.uniform(0.5, 1.0, 4); a = a / a.sum() * amp
        for c in range(4):
            w = 2 * np.pi * f[c]
            X[:, j] += a[c] * np.sin(w * t + ph[c])
            D[0][:, j] += a[c] * w * np.cos(w * t + ph[c])
            D[1][:, j] += -a[c] * w ** 2 * np.sin(w * t + ph[c])
            D[2][:, j] += -a[c] * w ** 3 * np.cos(w * t + ph[c])
    return X, D[0], D[1], D[2]


def feedforward(kind, M, plant, s, mu, Xd, XDd, XDDd):
    """Feedforward voltage along the desired normalised trajectory (K+1, n)."""
    if kind == "none":
        return np.zeros_like(Xd)
    if kind == "oracle":
        mo = plant.mot
        q, qd, qdd = mu + s * Xd, s * XDd, s * XDDd
        i_d = plant.inverse_q(q, qd, qdd) / (mo.eta * mo.Kt)
        di = np.gradient(i_d, Ts, axis=0)
        return mo.R * i_d + mo.L * di + mo.Ke * qd
    e = M.el()
    i_d = model_inv(M, Xd, XDd, XDDd) / M.gain(True).v
    di = np.gradient(i_d, Ts, axis=0)
    Lterm = 0.0 if M.qs else e["L"] * di
    return e["R"] * i_d + Lterm + e["Ke"] * s * XDd


def control_study(mods, seed, n_traj=3, T=5.0, kp=4.0, kd=0.1):
    plant, data = mods["plant"], mods["data"]
    n, s, mu = plant.n, data.s, data.mu
    rng = np.random.default_rng([seed, 101])
    traj = [desired(rng, n, T) for _ in range(n_traj)]
    K = len(traj[0][0]) - 1
    kinds = ["none", "qs", "em", "oracle"]
    FF = {k: np.stack([feedforward(k, mods.get(k), plant, s, mu, *tr[:3]) for tr in traj]) for k in kinds}
    Xd = np.stack([tr[0] for tr in traj]); XDd = np.stack([tr[1] for tr in traj])
    # batch: controllers x trajectories
    B = len(kinds) * n_traj
    Xd_b = np.tile(Xd, (len(kinds), 1, 1)); XDd_b = np.tile(XDd, (len(kinds), 1, 1))
    FF_b = np.concatenate([FF[k] for k in kinds])
    q0 = mu + s * Xd_b[:, 0]; qd0 = s * XDd_b[:, 0]
    m = plant.mot
    x0 = np.concatenate([q0, qd0, (FF_b[:, 0] - m.Ke * qd0) / m.R], 1)

    def ctrl(k, q_m, qd_est):
        x = (q_m - mu) / s; xd = qd_est / s
        return kp * (Xd_b[:, k] - x) + kd * (XDd_b[:, k] - xd) + FF_b[:, k]
    vstd = data.v.std(0)
    rec = run_loop(plant, x0, K, ctrl, np.random.default_rng([seed, 102]), v_std=vstd)
    ex = (rec["q"] - mu) / s - Xd_b                       # normalised tracking error
    eth = np.einsum("btj,ij->bti", rec["q"] - (mu + s * Xd_b), plant.A)   # joint-angle error (rad)
    out = {}
    for c, k in enumerate(kinds):
        sl = slice(c * n_traj, (c + 1) * n_traj)
        out[k] = dict(rms_x=float(np.sqrt(np.mean(ex[sl, 200:] ** 2))),
                      rms_theta_mrad=float(1e3 * np.sqrt(np.mean(eth[sl, 200:] ** 2))),
                      max_theta_mrad=float(1e3 * np.abs(eth[sl, 200:]).max()),
                      sat=float(np.mean(np.abs(rec["v"][sl]) >= m.Vmax - 1e-9)),
                      v_rms=float(np.sqrt(np.mean(rec["v"][sl] ** 2))))
    trace = dict(t=np.arange(K + 1) * Ts, eth=eth[:, :, :], kinds=kinds, n_traj=n_traj)
    return out, trace


# ---------------------------------------------------------------------------
# (2) sensorless current and external-torque estimation
# ---------------------------------------------------------------------------
def pulses(rng, B, n, K, amp, n_p=3, ramp=0.02, hold=0.2):
    E = np.zeros((B, K + 1, n)); info = []
    t = np.arange(K + 1) * Ts
    for b in range(B):
        starts = np.sort(rng.uniform(1.0, K * Ts - 1.0, n_p))
        for st in starts:
            j = rng.integers(0, n); sg_ = rng.choice([-1.0, 1.0])
            prof = np.clip((t - st) / ramp, 0, 1) * np.clip((st + 2 * ramp + hold - t) / ramp, 0, 1)
            E[b, :, j] += sg_ * amp[j] * prof
            info.append((b, j, st, sg_ * amp[j]))
    return E, info


def current_estimator(R, L, Ke_s, v, xd, i0):
    """Exact discretisation of L di/dt + R i + Ke s xd = v with measured v and estimated xd."""
    a = np.exp(-Ts * R / L) if L is not None else 0.0
    i = np.zeros_like(v); i[:, 0] = i0
    for k in range(v.shape[1] - 1):
        iss = (v[:, k] - Ke_s * xd[:, k]) / R
        i[:, k + 1] = iss + (i[:, k] - iss) * a
    return i


def momentum_observer(model, x, xd, u, KO):
    """Generalised-momentum observer in normalised coordinates; returns residual r (~ tau_ext)."""
    B, K1, n = x.shape
    X, XD = x.reshape(-1, n), xd.reshape(-1, n)
    with ad.no_grad():
        M, c, g = model.mech.terms(X, XD)
        f = model.friction(XD).v
    p = np.einsum("bij,bj->bi", M.v, XD).reshape(B, K1, n)
    beta = (Mdot_xd(model, X, XD) - c.v - g.v - f).reshape(B, K1, n)
    r = np.zeros_like(p); integ = np.zeros((B, n))
    for k in range(K1 - 1):
        integ += Ts * (u[:, k] + beta[:, k] + r[:, k])
        r[:, k + 1] = KO * (p[:, k + 1] - p[:, 0] - integ)
    return r


def oracle_observer(plant, q, qd, tau_m, KO, eps=1e-5):
    B, K1, n = q.shape
    Q, QD = q.reshape(-1, n), qd.reshape(-1, n)
    Mq = plant.Mq(Q)
    p = np.einsum("bij,bj->bi", Mq, QD).reshape(B, K1, n)
    Md = (plant.Mq(Q + eps * QD) - plant.Mq(Q - eps * QD)) / (2 * eps)
    hq = plant.inverse_q(Q, QD, np.zeros_like(QD))          # Coriolis + gravity + friction
    beta = (np.einsum("bij,bj->bi", Md, QD) - hq).reshape(B, K1, n)
    r = np.zeros_like(p); integ = np.zeros((B, n))
    for k in range(K1 - 1):
        integ += Ts * (tau_m[:, k] + beta[:, k] + r[:, k])
        r[:, k + 1] = KO * (p[:, k + 1] - p[:, 0] - integ)
    return r


def observer_study(mods, seed, n_traj=4, T=10.0, KO=25.0, rel_amp=0.3):
    plant, data, raw = mods["plant"], mods["data"], mods["raw"]
    n, s, mu, m, c = plant.n, data.s, data.mu, plant.mot, plant.ctrl
    rng = np.random.default_rng([seed, 201])
    K = int(round(T / Ts))
    refs = [reference(rng, T, Ts, c, n) for _ in range(n_traj)]
    thr = np.stack([r_[0] for r_ in refs]); thdr = np.stack([r_[1] for r_ in refs])
    vex = np.stack([multisine(rng, T, Ts, c["exc_amp"], n) for _ in range(n_traj)])
    amp = rel_amp * raw["tau"].reshape(-1, n).std(0)        # motor-side torque amplitude
    E, info = pulses(rng, n_traj, n, K, amp)
    q0 = thr[:, 0] @ plant.Ainv.T; qd0 = thdr[:, 0] @ plant.Ainv.T
    x0 = np.concatenate([q0, qd0, np.zeros_like(q0)], 1)

    def ctrl(k, q_m, qd_est):
        eth = thr[:, k] - q_m @ plant.A.T; ethd = thdr[:, k] - qd_est @ plant.A.T
        return c["Kp"] * (eth @ plant.Cinv.T) + c["Kd"] * (ethd @ plant.Cinv.T) + vex[:, k]
    rec = run_loop(plant, x0, K, ctrl, np.random.default_rng([seed, 202]), ext=lambda k: E[:, k],
                   v_std=data.v.std(0))
    x = (rec["q_m"] - mu) / s; xd = rec["qd_est"] / s
    i_true = rec["i"]; si = i_true.reshape(-1, n).std(0)
    res = {}
    est = {}
    for name in ("em", "qs"):
        M = mods[name]; e = M.el()
        if M.qs:
            ih = (rec["v_m"] - e["Ke"] * s * xd) / e["R"]
        else:
            ih = current_estimator(e["R"], e["L"], e["Ke"] * s, rec["v_m"], xd, (rec["v_m"][:, 0] - e["Ke"] * s * xd[:, 0]) / e["R"])
        u = M.gain(True).v * ih
        r = momentum_observer(M, x, xd, u, KO)
        # model torques are true/eta_anchor in x-units -> motor-side estimate in units of tau/eta_a
        est[name] = (ih, r / s)
    mo = plant.mot
    ih_o = current_estimator(mo.R, mo.L, mo.Ke, rec["v_m"], rec["qd_est"], (rec["v_m"][:, 0] - mo.Ke * rec["qd_est"][:, 0]) / mo.R)
    r_o = oracle_observer(plant, rec["q_m"], rec["qd_est"], mo.eta * mo.Kt * ih_o, KO)
    est["oracle"] = (ih_o, r_o)
    eta_a = mo.eta[0]
    hold_mask = np.zeros((n_traj, K + 1, n), bool); quiet = np.ones((n_traj, K + 1), bool)
    for b, j, st, a in info:
        k0, k1 = int((st + 0.02 + 0.12) / Ts), int((st + 0.02 + 0.2) / Ts)   # last 80 ms of the hold (settled)
        hold_mask[b, k0:k1, j] = True
        quiet[b, max(0, int(st / Ts) - 50):int((st + 0.3) / Ts) + 200] = False
    quiet[:, :1000] = False
    for name, (ih, rq) in est.items():
        scale = 1.0 if name == "oracle" else 1.0 / eta_a    # compare with tau_ext / eta_a for models
        truth = E * scale
        err_hold = (rq - truth)[hold_mask]
        ampv = np.array([abs(a) * scale for (_, j, _, a) in info])
        delays, detected, fp = [], 0, 0
        for (b, j, st, a) in info:
            k0 = int(st / Ts); seg = rq[b, k0:k0 + 300, j] * np.sign(a)
            hit = np.where(seg > 0.5 * abs(a) * scale)[0]
            if len(hit):
                detected += 1; delays.append(1e3 * hit[0] * Ts)
        thr_v = 0.5 * amp * scale
        fp = float(np.mean(np.any(np.abs(rq) > thr_v, -1)[quiet]))
        res[name] = dict(i_nrmse=float(100 * np.sqrt(np.mean(((ih - i_true) / si) ** 2))),
                         tau_hold_rel=float(100 * np.sqrt(np.mean(err_hold ** 2)) / np.mean(ampv)),
                         quiet_rms_rel=float(100 * np.sqrt(np.mean(rq[quiet] ** 2 / (amp * scale) ** 2))),
                         detected=detected, n_pulses=len(info),
                         delay_ms=float(np.median(delays)) if delays else float("nan"),
                         false_alarm_frac=fp)
    b0, j0, st0, _ = info[0]
    k0 = max(0, int((st0 - 0.3) / Ts)); k1 = min(K, int((st0 + 0.6) / Ts))
    trace = dict(t=np.arange(k0, k1 + 1) * Ts, joint=int(j0), truth=E[b0, k0:k1 + 1, j0] / eta_a,
                 em=est["em"][1][b0, k0:k1 + 1, j0], qs=est["qs"][1][b0, k0:k1 + 1, j0],
                 oracle=est["oracle"][1][b0, k0:k1 + 1, j0] / eta_a,
                 i_true=i_true[b0, k0:k1 + 1, j0], i_em=est["em"][0][b0, k0:k1 + 1, j0],
                 i_qs=est["qs"][0][b0, k0:k1 + 1, j0])
    return res, trace


# ---------------------------------------------------------------------------
# (3) online resistance tracking under thermal drift
# ---------------------------------------------------------------------------
def thermal(t, dT=50.0, tau=20.0):
    return dT * (1 - np.exp(-t / tau))


def rtrack_study(mods, seed, n_traj=2, T=60.0, h=10, lam=0.999, w=5):
    plant, data = mods["plant"], mods["data"]
    n, s, mu, m, c = plant.n, data.s, data.mu, plant.mot, plant.ctrl
    rng = np.random.default_rng([seed, 301])
    K = int(round(T / Ts)); t = np.arange(K + 1) * Ts
    refs = [reference(rng, T, Ts, c, n) for _ in range(n_traj)]
    thr = np.stack([r_[0] for r_ in refs]); thdr = np.stack([r_[1] for r_ in refs])
    vex = np.stack([multisine(rng, T, Ts, c["exc_amp"], n) for _ in range(n_traj)])
    Rs = 1 + ALPHA_CU * thermal(t)
    q0 = thr[:, 0] @ plant.Ainv.T; qd0 = thdr[:, 0] @ plant.Ainv.T
    x0 = np.concatenate([q0, qd0, np.zeros_like(q0)], 1)

    def ctrl(k, q_m, qd_est):
        eth = thr[:, k] - q_m @ plant.A.T; ethd = thdr[:, k] - qd_est @ plant.A.T
        return c["Kp"] * (eth @ plant.Cinv.T) + c["Kd"] * (ethd @ plant.Cinv.T) + vex[:, k]
    rec = run_loop(plant, x0, K, ctrl, np.random.default_rng([seed, 302]), Rscale=lambda k: Rs[k],
                   v_std=data.v.std(0))
    M = mods["em"]; e = M.el()
    Wt = sg_weights(w, 3, Ts)
    xm = (rec["q_m"] - mu) / s
    X, XD, XDD = sg(xm, Wt[0], w), sg(xm, Wt[1], w), sg(xm, Wt[2], w)   # 5-sample latency online
    out = {}
    ih = np.full_like(X, np.nan)
    sl = slice(w, K + 1 - w)
    ih[:, sl] = (model_inv(M, X[:, sl].reshape(-1, n), XD[:, sl].reshape(-1, n), XDD[:, sl].reshape(-1, n))
                 .reshape(n_traj, -1, n) / M.gain(True).v)
    # RLS on non-overlapping windows of h samples, one scalar resistance per motor and trajectory
    R_hat = np.tile(e["R"], (n_traj, 1)).astype(float); P = np.full((n_traj, n), 1e3)
    hist_t, hist_R = [], []
    v = rec["v_m"]; q = rec["q_m"]
    for k0 in range(w, K - w - h, h):
        k1 = k0 + h
        Iv = Ts * v[:, k0:k1].sum(1)
        Ii = Ts * 0.5 * (ih[:, k0 + 1:k1 + 1] + ih[:, k0:k1]).sum(1)
        dI = ih[:, k1] - ih[:, k0]
        y = Iv - e["L"] * dI - e["Ke"] * (q[:, k1] - q[:, k0])
        phi = Ii
        err = y - phi * R_hat
        Kg = P * phi / (lam + phi * P * phi)
        R_hat = R_hat + Kg * err
        P = (P - Kg * phi * P) / lam
        hist_t.append(k1 * Ts); hist_R.append(R_hat.copy())
    hist_t = np.array(hist_t); hist_R = np.array(hist_R)          # (W, B, n)
    R_true = m.R[None, None, :] * (1 + ALPHA_CU * thermal(hist_t))[:, None, None]
    sel = hist_t >= 10.0
    rel = np.abs(hist_R[sel] - R_true[sel]) / R_true[sel]
    dT_hat = (hist_R[-1] / e["R"] - 1) / ALPHA_CU                    # temperature-rise estimate
    out["R_track_mean_rel_err"] = float(100 * rel.mean())
    out["R_track_final_rel_err"] = [float(v_) for v_ in 100 * np.abs(hist_R[-1] - R_true[-1]).mean(0) / m.R / (1 + ALPHA_CU * thermal(hist_t[-1]))]
    out["dT_true_final"] = float(thermal(hist_t[-1]))
    out["dT_hat_final"] = [float(v_) for v_ in dT_hat.mean(0)]
    out["R_initial_rel_err_final"] = [float(v_) for v_ in 100 * np.abs(e["R"] - R_true[-1, 0]) / R_true[-1, 0]]
    # prediction over the last 10 s: fixed (initial) R vs tracked R
    from emrhpn import rollout
    dlast = dict(q=rec["q"][:, -10001:], qd=rec["qd"][:, -10001:], i=rec["i"][:, -10001:], v=rec["v"][:, -10001:],
                 tau=np.zeros_like(rec["q"][:, -10001:]), Ts=Ts, n=n)
    logR0 = M.logR.v.copy()
    out["roll_fixedR"] = rollout(M, dlast, mu, s, w=5)
    M.logR.v[...] = np.log(hist_R[np.searchsorted(hist_t, 50.0)].mean(0))
    out["roll_trackedR"] = rollout(M, dlast, mu, s, w=5)
    M.logR.v[...] = logR0
    trace = dict(t=hist_t, R_hat=hist_R[:, 0, :] / m.R, R_true=R_true[:, 0, :] / m.R)
    return out, trace


if __name__ == "__main__":
    system, trans, seed = sys.argv[1], sys.argv[2], int(sys.argv[3])
    path = os.path.join(APP, f"{system}_{trans}_{seed}.json")
    t0 = time.time()
    mods = get_models(system, trans, seed)
    res = dict(system=system, trans=trans, seed=seed, t_models=time.time() - t0)
    t1 = time.time(); res["control"], tr_c = control_study(mods, seed); res["t_control"] = time.time() - t1
    t1 = time.time(); res["observer"], tr_o = observer_study(mods, seed); res["t_observer"] = time.time() - t1
    t1 = time.time(); res["rtrack"], tr_r = rtrack_study(mods, seed); res["t_rtrack"] = time.time() - t1
    json.dump(res, open(path, "w"), indent=1, default=float)
    np.savez(os.path.join(APP, f"{system}_{trans}_{seed}_traces.npz"),
             **{f"c_{k}": np.asarray(v) for k, v in tr_c.items() if k != "kinds"},
             **{f"o_{k}": np.asarray(v) for k, v in tr_o.items()},
             **{f"r_{k}": np.asarray(v) for k, v in tr_r.items()})
    print(json.dumps(res, default=float)[:3000])
