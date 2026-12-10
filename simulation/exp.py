"""Cached data generation and single training/evaluation runs -> results/*.json."""
import os, json, time, hashlib, fcntl
import numpy as np
import ad
from plant import SYSTEMS, simulate, add_noise
from emrhpn import Data, EMModel, BlackBox, train, rollout, mech_metrics

ROOT = os.path.dirname(os.path.abspath(__file__))
CACHE, RESULTS = os.path.join(ROOT, "cache"), os.path.join(ROOT, "results")
os.makedirs(CACHE, exist_ok=True); os.makedirs(RESULTS, exist_ok=True)

SIZE = {("rhpn", "2R"): 32, ("rhpn", "3R"): 48, ("delan", "2R"): 64, ("delan", "3R"): 96,
        ("bb", "2R"): 64, ("bb", "3R"): 96}
N_TRAIN, T_TRAIN, N_TEST, T_TEST = 6, 10.0, 4, 5.0


def _key(**kw):
    return hashlib.md5(json.dumps(kw, sort_keys=True).encode()).hexdigest()[:12]


def sim_cached(system, trans, seed, kind, n_traj, T, tau_e_ms=2.0, **simkw):
    k = _key(system=system, trans=trans, seed=seed, kind=kind, n=n_traj, T=T, te=tau_e_ms, **simkw)
    path = os.path.join(CACHE, f"{system}_{trans}_{kind}_{k}.npz")

    def load():
        z = np.load(path)
        d = {kk: z[kk] for kk in z.files}
        d["Ts"] = float(d["Ts"]); d["n"] = int(d["n"])
        return d
    if os.path.exists(path):
        return load()
    with open(path + ".lock", "w") as lf:
        fcntl.flock(lf, fcntl.LOCK_EX)
        try:
            if os.path.exists(path):
                return load()
            plant = SYSTEMS[system](trans, tau_e_ms)
            salt = int(hashlib.md5(kind.encode()).hexdigest()[:8], 16)
            d = simulate(plant, np.random.default_rng([seed, salt]), n_traj, T=T, **simkw)
            tmp = path + ".tmp.npz"; np.savez(tmp, **d); os.replace(tmp, path)
            return d
        finally:
            fcntl.flock(lf, fcntl.LOCK_UN)


def test_sets(system, trans, tau_e_ms=2.0):
    b = dict(system=system, trans=trans, seed=999, n_traj=N_TEST, T=T_TEST, tau_e_ms=tau_e_ms)
    return {"id": sim_cached(kind="test", **b),
            "freq": sim_cached(kind="ood_freq", freq_scale=2.0, **b),
            "range": sim_cached(kind="ood_range", amp_scale=1.5, **b)}


def anchor_index(plant, anchor_joint=None):
    """Index of the gain-anchor joint of each coupled group (default: first joint of the group)."""
    a = np.zeros(plant.n, int)
    for comp in plant.components:
        j = anchor_joint if (anchor_joint is not None and anchor_joint in comp) else comp[0]
        a[comp] = j
    return a


def anchors(plant, sensing, anchor, relgain, anchor_joint=None):
    n = plant.n
    first = np.zeros(n, bool)
    first[np.unique(anchor_index(plant, anchor_joint))] = True
    if sensing == "I":
        return np.zeros(n, bool), (~first if relgain else np.zeros(n, bool))
    if anchor == "all":
        return np.ones(n, bool), ~first
    if anchor == "comp":
        return first.copy(), np.zeros(n, bool)
    if anchor == "none":
        return np.zeros(n, bool), np.zeros(n, bool)
    if anchor == "single":
        R = np.zeros(n, bool); R[0] = True
        return R, np.zeros(n, bool)
    raise ValueError(anchor)


def run(system, trans, method, sensing, seed, anchor="all", relgain=True, collocation=True,
        q_abs=5e-4, i_rel=0.01, tau_e_ms=2.0, freq_init_scale=0.5, iters=3000, h_I=10, tag="",
        verbose=0, ood=True, sg_w=5, pointwise=False, box=3.0, train_kw=None,
        size=None, anchor_joint=None, n_train=N_TRAIN, gam_oracle=False, final_loss=True, exact=False):
    """One training/evaluation run. Options after train_kw (gain-bias study) enter the result key only
    when they differ from the defaults, so results of the paper keep their file names.
      size: hidden width of the networks; anchor_joint: joint with gamma = 1 in its group;
      n_train: number of training trajectories; gam_oracle: gains fixed to the true efficiency ratios;
      final_loss: evaluate the training loss after training (mean over 100 fixed batches);
      exact: train on the exact simulated signals (no noise, exact derivatives, unfiltered current)."""
    cfg = dict(system=system, trans=trans, method=method, sensing=sensing, seed=seed, anchor=anchor,
               relgain=relgain, collocation=collocation, q_abs=q_abs, i_rel=i_rel, tau_e_ms=tau_e_ms,
               freq_init_scale=freq_init_scale, iters=iters, h_I=h_I)
    if sg_w != 5:
        cfg["sg_w"] = sg_w
    if pointwise:
        cfg["pointwise"] = True
    if box != 3.0:
        cfg["box"] = box
    if train_kw:
        cfg["train_kw"] = train_kw
    if size is not None:
        cfg["size"] = int(size)
    if anchor_joint is not None:
        cfg["anchor_joint"] = int(anchor_joint)
    if n_train != N_TRAIN:
        cfg["n_train"] = int(n_train)
    if gam_oracle:
        cfg["gam_oracle"] = True
    if exact:
        cfg["exact"] = True
    key = _key(**cfg)
    path = os.path.join(RESULTS, f"{tag}{system}_{trans}_{method}_{sensing}_{key}.json")
    if os.path.exists(path):
        return json.load(open(path))
    plant = SYSTEMS[system](trans, tau_e_ms)
    raw = sim_cached(system, trans, seed, "train", n_train, T_TRAIN, tau_e_ms=tau_e_ms, **(train_kw or {}))
    meas = add_noise(raw, np.random.default_rng([seed, 7]), q_abs=q_abs, i_rel=i_rel)
    if exact:
        ex = dict(raw)
        T_, K_, n_ = raw["q"].shape
        st = np.concatenate([raw["q"], raw["qd"], raw["i"]], 2).reshape(-1, 3 * n_)
        dx, _ = plant.deriv(st, raw["v"].reshape(-1, n_))
        ex["qdd"] = dx[:, n_:2 * n_].reshape(T_, K_, n_)
        data = Data(ex, measured=False, h_I=h_I, w=sg_w, exact=True)
    else:
        data = Data(meas, measured=True, h_I=h_I, w=sg_w)
    rng = np.random.default_rng([seed, 3])
    m = plant.mot
    fac = lambda: np.exp(rng.uniform(-np.log(2), np.log(2), plant.n))
    el_init = dict(R=m.R * fac(), L=m.L * fac(), Ke=m.Ke * fac())
    R_meas = m.R * (1 + 0.01 * rng.standard_normal(plant.n))
    if method == "BB":
        model = BlackBox(rng, data, sensing, size or SIZE[("bb", system)])
        it = 4 * iters
    else:
        mech = "rhpn" if method == "EM-RHPN" else "delan"
        qs = method == "QS-DeLaN"
        R_fixed, gam_free = anchors(plant, sensing, anchor, relgain, anchor_joint)
        model = EMModel(rng, data, mech, sensing, size or SIZE[(mech, system)], el_init, R_meas, R_fixed,
                        gam_free, collocation=collocation, freq_init_scale=freq_init_scale,
                        pointwise=pointwise, box=box, qs=qs)
        aidx = anchor_index(plant, anchor_joint)
        if gam_oracle:
            model.loggam.v[...] = np.log(m.eta / m.eta[aidx])
            model.gam_free = np.zeros(plant.n, bool)
        it = iters
    t_train = train(model, data, np.random.default_rng([seed, 11]), iters=it, log=verbose)
    out = dict(cfg=cfg, train_time=t_train, nparams=model.nparams())
    if final_loss and method != "BB":
        frng = np.random.default_rng([seed, 99])
        with ad.no_grad():
            out["final_loss"] = float(np.mean([model.loss(data, frng)[0].v for _ in range(100)]))
    ts = test_sets(system, trans, tau_e_ms)
    for name, d in ts.items():
        if name != "id" and not ood:
            continue
        t0 = time.time()
        out["roll_" + name] = rollout(model, d, data.mu, data.s, w=sg_w)
        if name == "id":
            out["roll_time"] = time.time() - t0
    if method != "BB":
        out["mech"] = mech_metrics(model, plant, ts["id"], data.mu, data.s, np.random.default_rng(5),
                                   anchor_idx=aidx)
        e = model.el()
        eta_ref = m.eta[aidx]
        out["el_true"] = dict(R=m.R.tolist(), L=m.L.tolist(), Ke=m.Ke.tolist(), gam=(m.eta / eta_ref).tolist())
        out["el_est"] = {k: np.asarray(v).tolist() for k, v in e.items()}
        out["el_init"] = {k: np.asarray(v).tolist() for k, v in el_init.items()}
        out["R_meas"] = R_meas.tolist()
        out["R_fixed"] = model.R_fixed.tolist()
        if method == "EM-RHPN":
            out["freqs"] = model.mech.net.frequencies().tolist()
    json.dump(out, open(path, "w"), indent=1, default=float)
    return out
