"""Excitation design for weakly coupled joint groups (3R coupled arm).

Stage 1: the model identified from the default data (configuration V) gives the sensitivity of the
model torque to a relative scaling delta of the yaw group {1} against the pitch group {2,3}
(the part of the Christoffel term that Proposition 2 uses to pin the relative gains):
    k in pitch:  s_k = -1/2 dM_11/dx_k * xd_1^2
    k = yaw:     s_1 = +1/2 sum_{i,j in pitch} dM_ij/dx_1 * xd_i xd_j
The criterion Phi = mean_t sum_k (s_k / sigma_tau,k)^2 is evaluated along candidate reference
trajectories (yaw amplitude x bandwidth); the best feasible candidate is used to collect new data,
and the models are re-identified (configurations I and V).
Usage: python excitation.py SEED
"""
import os, sys, json
import numpy as np
import ad
from plant import SYSTEMS, reference
from applications import get_models, model_inv, Ts
from exp import run

ROOT = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(ROOT, "app_results")
YAW = [0]; PITCH = [1, 2]
CANDIDATES = [(a, f) for a in (1.0, 1.5, 2.0) for f in (0.5, 0.8)]


def dM_dx(model, x, eps=1e-4):
    B, n = x.shape
    out = np.zeros((B, n, n, n))
    with ad.no_grad():
        for k in range(n):
            e = np.zeros(n); e[k] = eps
            out[..., k] = (model.mech.M_only(x + e).v - model.mech.M_only(x - e).v) / (2 * eps)
    return out


def criterion(model, x, xd):
    dM = dM_dx(model, x)
    s = np.zeros_like(x)
    for k in PITCH:
        s[:, k] = -0.5 * dM[:, 0, 0, k] * xd[:, 0] ** 2
    s[:, 0] = 0.5 * np.einsum("bij,bi,bj->b", dM[:, 1:, 1:, 0], xd[:, 1:], xd[:, 1:])
    return float(np.mean(np.sum((s / model.tau_s) ** 2, 1))), s


def candidate_traj(plant, seed, a, f, n_traj=6, T=10.0):
    c = dict(plant.ctrl); c["amp"] = c["amp"] * np.array([a, 1.0, 1.0])
    rng = np.random.default_rng([seed, 401])
    refs = [reference(rng, T, Ts, c, plant.n, fmax=f) for _ in range(n_traj)]
    th = np.concatenate([r[0] for r in refs]); thd = np.concatenate([r[1] for r in refs])
    return th @ plant.Ainv.T, thd @ plant.Ainv.T


if __name__ == "__main__":
    seed = int(sys.argv[1])
    mods = get_models("3R", "coupled", seed)
    plant, data, M = mods["plant"], mods["data"], mods["em"]
    e = M.el()
    rows = []
    for a, f in CANDIDATES:
        q, qd = candidate_traj(plant, seed, a, f)
        sub = slice(None, None, 10)
        x, xd = (q[sub] - data.mu) / data.s, qd[sub] / data.s
        xdd = np.gradient(xd, 10 * Ts, axis=0)
        phi, _ = criterion(M, x, xd)
        i_ff = model_inv(M, x, xd, xdd) / M.gain(True).v
        v_ff = e["R"] * i_ff + e["L"] * np.gradient(i_ff, 10 * Ts, axis=0) + e["Ke"] * data.s * xd
        v99 = float(np.percentile(np.abs(v_ff), 99))
        rows.append(dict(yaw_amp=a, ref_fmax=f, phi=phi, v99=v99, feasible=v99 < 0.8 * plant.mot.Vmax))
    phi0 = rows[0]["phi"]
    feas = [r for r in rows if r["feasible"]]
    best = max(feas, key=lambda r: r["phi"])
    res = dict(seed=seed, candidates=rows, chosen=best, phi_gain=best["phi"] / phi0)
    tk = dict(amp_scale=[best["yaw_amp"], 1.0, 1.0], ref_fmax=best["ref_fmax"])
    for se in ("I", "V"):
        r = run("3R", "coupled", "EM-DeLaN", se, seed, train_kw=tk, ood=False)
        res[f"designed_{se}"] = dict(roll=r["roll_id"], gam=r["el_est"]["gam"], gam_true=r["el_true"]["gam"],
                                     L=r["el_est"]["L"], Ke=r["el_est"]["Ke"], M_err=r["mech"]["M_err"])
    json.dump(res, open(os.path.join(OUT, f"excitation_3R_{seed}.json"), "w"), indent=1, default=float)
    print(json.dumps(res, default=float)[:2000])
