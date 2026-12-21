"""Numerical check of the equivalence transformations of Proposition 3 (EM-DeLaN paper).
Simulates models in normalised coordinates under the same voltage input and compares the motion."""
import numpy as np, json
dt, T = 1e-4, 2.0
t = np.arange(0, T + dt / 2, dt)
def volt(tt, n):
    k = np.arange(1, n + 1)[:, None]
    return (0.6 * np.sin(2 * np.pi * 1.3 * k * tt) + 0.4 * np.sin(2 * np.pi * 3.7 * tt / k + k)) * (1 - np.exp(-tt / 0.05))

class Model:
    """M(x) xdd + c + g + f = S Gam Ke i ;  L di/dt + R i + Ke S xd = v   (L=None: quasi-static)"""
    def __init__(s, kind, d, Gam, R, L, Ke, Dv, Cc, S, fextra=None, w=0.05):
        s.kind, s.d, s.Gam, s.R, s.L, s.Ke, s.Dv, s.Cc, s.S, s.w = kind, np.asarray(d, float), Gam, R, L, Ke, Dv, Cc, S, w
        s.fextra = fextra if fextra is not None else np.zeros_like(Dv)
    def Mcg(s, x, xd):
        d = s.d
        if s.kind == "coupled":          # 2R arm, one coupled group (d scalar or per joint to test violation)
            a, b, c = 2.0, 0.6, 0.5; c2 = np.cos(x[1]); s2 = np.sin(x[1])
            M = np.array([[a + 2 * b * c2, c + b * c2], [c + b * c2, c]])
            cv = np.array([-b * s2 * (2 * xd[0] * xd[1] + xd[1] ** 2), b * s2 * xd[0] ** 2])
            g = np.array([-3.0 * np.sin(x[0]) - 1.0 * np.sin(x[0] + x[1]), -1.0 * np.sin(x[0] + x[1])])
        else:                            # two decoupled joints with configuration-dependent inertia
            m = np.array([1.0 + 0.4 * np.cos(x[0]), 0.8 + 0.3 * np.sin(x[1])])
            dm = np.array([-0.4 * np.sin(x[0]), 0.3 * np.cos(x[1])])
            M = np.diag(m); cv = 0.5 * dm * xd ** 2
            g = np.array([-2.0 * np.sin(x[0]), -0.7 * np.sin(x[1])])
        D = np.diag(d)
        return D @ M, D @ cv, D @ g      # scaled Lagrangian terms (valid when d is constant per group)
    def rhs(s, z, v):
        n = 2; x, xd = z[:n], z[n:2 * n]
        M, cv, g = s.Mcg(x, xd)
        f = s.d * (s.Dv * xd + s.Cc * np.tanh(xd / s.w)) + s.fextra * xd
        if s.L is None:
            i = (v - s.Ke * s.S * xd) / s.R
            return np.concatenate([xd, np.linalg.solve(M, s.S * s.Gam * s.Ke * i - cv - g - f)])
        i = z[2 * n:]
        xdd = np.linalg.solve(M, s.S * s.Gam * s.Ke * i - cv - g - f)
        return np.concatenate([xd, xdd, (v - s.R * i - s.Ke * s.S * xd) / s.L])
    def sim(s, i0=None):
        z = np.zeros(4 if s.L is None else 6)
        if i0 is not None: z[4:] = i0
        V = volt(t, 2); X = np.zeros((len(t), 2)); I = np.zeros((len(t), 2))
        for k in range(len(t) - 1):
            v = 0.5 * (V[:, k] + V[:, k + 1])
            k1 = s.rhs(z, V[:, k]); k2 = s.rhs(z + dt / 2 * k1, v); k3 = s.rhs(z + dt / 2 * k2, v); k4 = s.rhs(z + dt * k3, V[:, k + 1])
            z = z + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4); X[k + 1] = z[:2]
            if s.L is not None: I[k + 1] = z[4:]
        return X, I

base = dict(Gam=np.array([1.0, 0.85]), R=np.array([1.5, 1.8]), L=np.array([3e-3, 4e-3]), Ke=np.array([0.8, 0.7]),
            Dv=np.array([0.05, 0.04]), Cc=np.array([0.02, 0.03]), S=np.array([1.0, 1.3]))
res = {}
def compare(name, m0, m1, iscale=None):
    X0, I0 = m0.sim(); X1, I1 = m1.sim()
    ex = float(np.max(np.abs(X1 - X0)) / np.max(np.abs(X0)))
    out = dict(motion_rel_max_diff=ex)
    if iscale is not None:
        out["current_ratio"] = [float(np.median(I1[100:, j] / I0[100:, j])) for j in range(2)]
        out["predicted_ratio"] = [float(x) for x in iscale]
    res[name] = out; print(name, out)

E = np.array([1.4, 0.7])
# (i) one coupled group: D = d I
d = 1.7; b = dict(base)
m0 = Model("coupled", [1, 1], **b)
m1 = Model("coupled", [d, d], Gam=E * b["Gam"], R=b["R"] * E / d, L=b["L"] * E / d, Ke=b["Ke"], Dv=b["Dv"], Cc=b["Cc"], S=b["S"])
compare("(i) coupled, D=1.7 I, E=diag(1.4,0.7)", m0, m1, iscale=d / E)
dv = np.array([1.0, 1.3])
# (i) two groups: D = diag(d1, d2)
m3 = Model("decoupled", [1, 1], **b)
m4 = Model("decoupled", dv, Gam=E * b["Gam"], R=b["R"] * E / dv, L=b["L"] * E / dv, Ke=b["Ke"], Dv=b["Dv"], Cc=b["Cc"], S=b["S"])
compare("(i) two groups, D=diag(1,1.3), E=diag(1.4,0.7)", m3, m4, iscale=dv / E)
# (iii) QS: Ke' < Ke + P Dv / S ; Gam' = d Gam Ke/Ke', R unchanged, f' = d f - d P^-1 (Ke'-Ke) S xd
bq = dict(base); bq["L"] = None
q0 = Model("coupled", [1, 1], **bq)
P = bq["R"] / (bq["S"] * bq["Gam"] * bq["Ke"])
Kp = bq["Ke"] + 0.8 * P * bq["Dv"] / bq["S"]
q1 = Model("coupled", [d, d], Gam=d * bq["Gam"] * bq["Ke"] / Kp, R=bq["R"], L=None, Ke=Kp, Dv=bq["Dv"], Cc=bq["Cc"], S=bq["S"],
           fextra=-d * (Kp - bq["Ke"]) * bq["S"] / P)
compare("(iii) QS, Ke'=Ke+0.8 P Dv/S", q0, q1)
# same transformation with L>0 is not an invariance (Remark 1)
f0 = Model("coupled", [1, 1], **b)
P = b["R"] / (b["S"] * b["Gam"] * b["Ke"]); Kp = b["Ke"] + 0.8 * P * b["Dv"] / b["S"]
f1 = Model("coupled", [1, 1], Gam=b["Gam"] * b["Ke"] / Kp, R=b["R"], L=b["L"], Ke=Kp, Dv=b["Dv"], Cc=b["Cc"], S=b["S"], fextra=-(Kp - b["Ke"]) * b["S"] / P)
compare("(iii) transformation applied with L>0 (tau_e 2 ms)", f0, f1)

# constant-inertia counterexample (single joint): J q'' + b q' = g i ; L i' + R i + Ke q' = v
def sim1(J, bb, g, R, L, Ke):
    z = np.zeros(3); V = volt(t, 1)[0]; Q = np.zeros(len(t))
    fr = lambda z, v: np.array([z[1], (g * z[2] - bb * z[1]) / J, (v - R * z[2] - Ke * z[1]) / L])
    for k in range(len(t) - 1):
        v = 0.5 * (V[k] + V[k + 1]); k1 = fr(z, V[k]); k2 = fr(z + dt / 2 * k1, v); k3 = fr(z + dt / 2 * k2, v); k4 = fr(z + dt * k3, V[k + 1])
        z = z + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4); Q[k + 1] = z[0]
    return Q
Qa = sim1(1.0, 1.0, 1.0, 1.0, 1.0, 1.0); Qb = sim1(1.0, 0.5, 1.0, 1.5, 1.0, 1.25)
res["constant-inertia counterexample (Ke 1.0 vs 1.25)"] = dict(motion_rel_max_diff=float(np.max(np.abs(Qb - Qa)) / np.max(np.abs(Qa))))
print(res)
json.dump(res, open("/home/claude/equiv/equivalence_check.json", "w"), indent=1)
