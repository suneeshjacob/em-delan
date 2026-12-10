"""Identification on the real SO-ARM101 data (configuration V: voltage = duty x supply voltage, output-shaft
encoders, winding resistances measured by the stall test). Train on excite_s1 + excite_s2, test on excite_s3.
The servo's current register (supply current = |duty| x motor current) is used ONLY for validation.

Usage: python so101_ident.py DATA_DIR OUT_DIR [iters] [seed]
"""
import os, sys, json, time
import numpy as np
from scipy.signal import savgol_filter
import ad, emrhpn
from emrhpn import Data, EMModel, BlackBox, train

DATA, OUT = sys.argv[1], sys.argv[2]
ITERS = int(sys.argv[3]) if len(sys.argv) > 3 else 3000
SEED = int(sys.argv[4]) if len(sys.argv) > 4 else 1
KINDS = sys.argv[5].split(",") if len(sys.argv) > 5 else ["EM", "QS", "BB", "EMk", "QSk", "EMd", "QSd"]
# Fixed back-EMF constants (V s/rad, output shaft):
#  k: regression of the current register on the TRAINING runs s1, s2 (one-off current calibration)
#  d: STS3215 datasheet, Ke = (V - R i0)/w0 with V = 12 V, no-load current i0 = 0.19 A, no-load speed
#     0.222 s/60 deg (w0 = 4.717 rad/s) and the measured R (current-free)
KE_FIX = {"k": np.array([1.965, 2.27, 2.06, 2.21, 2.035])}
_w0, _i0 = (np.pi / 3) / 0.222, 0.19
KE_FIX["d"] = (12.0 - np.array([3.60, 3.75, 3.59, 3.91, 3.71]) * _i0) / _w0


class FixedKe(EMModel):
    """EM/QS model with the back-EMF constants held at independently obtained values."""
    def _masked(self):
        super()._masked()
        if self.logKe.g is not None:
            self.logKe.g[:] = 0.0
os.makedirs(OUT, exist_ok=True)
N = 5
R_MEAS = np.array([3.60, 3.75, 3.59, 3.91, 3.71])        # stall test (ohm)
SG_W = 25                                                # 51-sample derivative filter (~94 ms at 543 Hz)
H_WIN = 20                                               # integral windows of 20 samples
emrhpn.COUL_W = 0.05                                     # Coulomb transition width (rad/s at the output shaft)
TRIM, SEG = 3.5, 11.0                                    # drop the fade-in/out; segment length (s)
TS_COMMON = 0.00184                                      # ~543 Hz, the median logging period of all three runs


def load_run(tag):
    z = np.load(os.path.join(DATA, f"{tag}.npz"))
    t = z["t"]; Ts = TS_COMMON                           # common resampling period for all runs
    tu = np.arange(t[0] + TRIM, t[-1] - TRIM, Ts)
    q = np.column_stack([np.interp(tu, t, z["pos"][:, k] * 2 * np.pi / 4096) for k in range(N)])
    d = np.column_stack([np.interp(tu, t, z["duty_signed_raw"][:, k] / 1000) for k in range(N)])
    vb = np.column_stack([np.interp(tu, t, z["volt_raw"][:, k] / 10) for k in range(N)])
    isup = np.column_stack([np.interp(tu, t, z["cur_raw"][:, k] * 0.0065) for k in range(N)])
    K = int(SEG / Ts)
    nseg = len(tu) // K
    cut = lambda a: a[:nseg * K].reshape(nseg, K, N)
    return dict(q=cut(q), duty=cut(d), v=cut(d * vb), isup=cut(isup), Ts=Ts, n=N)


def as_data_dict(r):
    """Data() wants q/i/v (and *_m); the current is not used in configuration V, a placeholder is given."""
    zero = np.zeros_like(r["q"])
    return dict(q=r["q"], q_m=r["q"], v=r["v"], v_m=r["v"], i=zero, i_m=zero, Ts=r["Ts"], n=N)


def concat(a, b):
    out = {k: np.concatenate([a[k], b[k]], 0) for k in ("q", "duty", "v", "isup")}
    out.update(Ts=0.5 * (a["Ts"] + b["Ts"]), n=N)
    return out


def evaluate(model, kind, r, mu, s, H=110, stride=55, nsub=4, traces=False):
    """Open-loop rollouts of H samples (0.2 s) from the filtered measured state, driven by the logged voltage.
    Velocity reference: Savitzky-Golay velocity of the measured positions. Current check: predicted supply
    current |duty| x |i_hat| against the servo's current register."""
    Ts = r["Ts"]
    x = (r["q"] - mu) / s
    X = savgol_filter(x, 2 * SG_W + 1, 3, axis=1)
    XD = savgol_filter(x, 2 * SG_W + 1, 3, deriv=1, delta=Ts, axis=1)
    XDD = savgol_filter(x, 2 * SG_W + 1, 3, deriv=2, delta=Ts, axis=1)
    V, D, IS = r["v"], r["duty"], r["isup"]
    T_, K, _ = x.shape
    st = np.arange(SG_W, K - SG_W - H - 1, stride)
    tt = np.repeat(np.arange(T_), len(st)); ss = np.tile(st, T_)
    if kind == "BB":
        z = np.concatenate([X[tt, ss], XD[tt, ss]], 1)
    elif kind == "QS":
        e = model.el()
        z = np.concatenate([X[tt, ss], XD[tt, ss], (V[tt, ss] - e["Ke"] * model.s * XD[tt, ss]) / e["R"]], 1)
    else:
        z = np.concatenate([X[tt, ss], XD[tt, ss], model.init_current(X[tt, ss], XD[tt, ss], XDD[tt, ss], None)], 1)
    h = Ts / nsub
    Px = np.zeros((len(tt), H, N)); Pv = np.zeros_like(Px); Pi = np.full_like(Px, np.nan)
    Tx = np.zeros_like(Px); Tv = np.zeros_like(Px); Ti = np.zeros_like(Px); Dd = np.zeros_like(Px)
    lim = 50 * np.abs(XD).reshape(-1, N).max(0)
    div = np.zeros(len(tt), bool)
    for k in range(H):
        v = V[tt, ss + k]
        for _ in range(nsub):
            z = model.step(z, v, h)
            bad = ~np.all(np.isfinite(z), 1) | np.any(np.abs(z[:, N:2 * N]) > lim, 1)
            if bad.any():
                div |= bad; z = np.where(np.isfinite(z), z, 0.0)
                z[:, N:2 * N] = np.clip(z[:, N:2 * N], -lim, lim)
        Px[:, k], Pv[:, k] = z[:, :N], z[:, N:2 * N]
        if kind != "BB":
            Pi[:, k] = z[:, 2 * N:]
        Tx[:, k], Tv[:, k] = X[tt, ss + k + 1], XD[tt, ss + k + 1]
        Ti[:, k], Dd[:, k] = IS[tt, ss + k + 1], D[tt, ss + k + 1]
    nr = lambda P, T: [float(100 * np.sqrt(np.mean((P[..., j] - T[..., j]) ** 2)) / T[..., j].std()) for j in range(N)]
    res = dict(nrmse_x=nr(Px, Tx), nrmse_xd=nr(Pv, Tv), diverged=float(div.mean()), windows=int(len(tt)))
    if kind != "BB":
        Psup = np.abs(Dd) * np.abs(Pi)                           # predicted supply current (A)
        res["nrmse_isup"] = nr(Psup, Ti)
        res["corr_isup"] = [float(np.corrcoef(Psup[..., j].ravel(), Ti[..., j].ravel())[0, 1]) for j in range(N)]
        res["isup_mean_meas_mA"] = [float(1e3 * Ti[..., j].mean()) for j in range(N)]
        res["isup_mean_pred_mA"] = [float(1e3 * Psup[..., j].mean()) for j in range(N)]
    # hold-velocity baseline (predict the initial velocity for the whole window)
    res["nrmse_xd_hold"] = nr(np.repeat(XD[tt, ss][:, None], H, 1), Tv)
    if traces:   # non-overlapping windows of the first test segment, physical units
        m = tt == 0
        res["_tr"] = dict(t=((ss[m][:, None] + 1 + np.arange(H)[None]) * Ts).tolist(),
                          qd_meas=(Tv[m] * s).tolist(), qd_pred=(Pv[m] * s).tolist(),
                          isup_meas=Ti[m].tolist(), isup_pred=(np.abs(Dd[m]) * np.abs(Pi[m])).tolist() if kind != "BB" else None)
    return res


if __name__ == "__main__":
    tr = concat(load_run("excite_s1"), load_run("excite_s2"))
    te = load_run("excite_s3")
    print(f"train {tr['q'].shape}, test {te['q'].shape}, Ts {tr['Ts'] * 1e3:.3f} ms", flush=True)
    data = Data(as_data_dict(tr), measured=True, w=SG_W, h_I=H_WIN)
    mu, s = data.mu, data.s
    rng0 = np.random.default_rng([SEED, 3])
    el_init = dict(R=R_MEAS.copy(), L=np.full(N, 1e-3), Ke=np.full(N, 1.5))   # deliberately rough Ke and L guesses
    R_fixed = np.ones(N, bool)
    gam_free = np.array([False, True, True, True, True])                      # gamma_1 = 1 (anchor)
    results = dict(config=dict(iters=ITERS, seed=SEED, sg_w=SG_W, h=H_WIN, coul_w=emrhpn.COUL_W, R_meas=R_MEAS.tolist(),
                               train_segments=int(tr["q"].shape[0]), test_segments=int(te["q"].shape[0]),
                               seg_s=SEG, Ts=tr["Ts"]))
    for kind in KINDS:
        t0 = time.time()
        rng = np.random.default_rng([SEED, 3])
        ek = "BB" if kind == "BB" else kind[:2]
        if kind == "BB":
            model = BlackBox(rng, data, "V", 96)
            train(model, data, np.random.default_rng([SEED, 11]), iters=4 * ITERS)
        elif len(kind) == 3:
            eli = dict(el_init, Ke=KE_FIX[kind[2]].copy())
            model = FixedKe(rng, data, "delan", "V", 96, eli, R_MEAS, R_fixed, gam_free, qs=(ek == "QS"))
            train(model, data, np.random.default_rng([SEED, 11]), iters=ITERS)
        else:
            model = EMModel(rng, data, "delan", "V", 96, el_init, R_MEAS, R_fixed, gam_free, qs=(ek == "QS"))
            train(model, data, np.random.default_rng([SEED, 11]), iters=ITERS)
        r = evaluate(model, ek, te, mu, s)
        r["long"] = evaluate(model, ek, te, mu, s, H=545, stride=270)
        tr_ = evaluate(model, ek, te, mu, s, H=545, stride=545, traces=True)["_tr"]
        r["train_time_s"] = time.time() - t0
        if kind != "BB":
            e = model.el()
            gam = np.exp(model.loggam.v)
            D = np.exp(model.logD.v); Cc = np.exp(model.logCc.v)
            r["Ke"] = e["Ke"].tolist(); r["L"] = e["L"].tolist(); r["gam"] = gam.tolist()
            # voltage-equivalent viscous coefficient R D/(gamma Ke s^2) (V s/rad): the term collinear with Ke
            bv = e["R"] * D / (gam * e["Ke"] * s ** 2)
            r["bv"] = bv.tolist(); r["Ke_plus_bv"] = (e["Ke"] + bv).tolist()
            r["Dv_out"] = (D / s ** 2).tolist(); r["Cc_out"] = (Cc / s).tolist()   # x-units torque -> per output rad
        EXTRA = [x for x in os.environ.get("EXTRA_TEST", "").split(",") if x]
        if EXTRA:
            r["extra"] = {}
            for tag in EXTRA:
                rx = load_run(tag)
                r["extra"][tag] = dict(short=evaluate(model, ek, rx, mu, s), long=evaluate(model, ek, rx, mu, s, H=545, stride=270))
        r["train_eval"] = evaluate(model, ek, dict(q=tr["q"][:2], duty=tr["duty"][:2], v=tr["v"][:2], isup=tr["isup"][:2],
                                                   Ts=tr["Ts"], n=N), mu, s)
        results[kind] = r
        json.dump(tr_, open(os.path.join(OUT, f"traces_s{SEED}_it{ITERS}_{kind}.json"), "w"))
        print(kind, json.dumps({k: (np.round(v, 2).tolist() if isinstance(v, list) else v) for k, v in r.items()
                                if k not in ("train_eval", "long", "extra")}), flush=True)
        json.dump(results, open(os.path.join(OUT, f"so101_ident_s{SEED}_it{ITERS}_{'_'.join(KINDS)}.json"), "w"),
                  indent=1, default=float)
