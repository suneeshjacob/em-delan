"""Job runner for the EM-DeLaN study on a multi-core machine.

Usage:  python hpc_jobs.py STAGE        (STAGE = check | repro | seeds | bias | bias2 | iters10k)
Environment:
  NWORK        number of parallel worker processes (default: CPU quota of the job)
  EXTRA_SEEDS  seeds of the 'seeds' stage, e.g. "6-20" (default) or "6-10"
  BIAS_SEEDS   seeds of the cheap gain-bias variants (default "1-10")
  BIAS_SEEDS_LONG  seeds of the 30k-iteration and combined variants (default "1-5")

Every task is skipped when its result file already exists, so a stage can be restarted after an
interruption and only the missing runs are computed.
"""
import os, sys, time, json, subprocess, traceback
import multiprocessing as mp

ROOT = os.path.dirname(os.path.abspath(__file__))
LOGS = os.path.join(ROOT, "logs")
os.makedirs(LOGS, exist_ok=True)
PAPER_SEEDS = [1, 2, 3, 4, 5]


def seeds_from(spec):
    out = []
    for part in spec.split(","):
        if "-" in part:
            a, b = part.split("-"); out += list(range(int(a), int(b) + 1))
        elif part.strip():
            out.append(int(part))
    return out


def ncpu():
    try:
        q, p = open("/sys/fs/cgroup/cpu.max").read().split()
        if q != "max":
            return max(1, int(int(q) / int(p)))
    except Exception:
        pass
    return len(os.sched_getaffinity(0))


# ---------------------------------------------------------------------------- task lists
def R(cost=1.0, **kw):                        # a training run via exp.run
    return ("run", kw, cost)


def S(cmd, out, log, cost=6.0):               # a script run as a subprocess (skipped if `out` exists)
    return ("sub", dict(cmd=cmd, out=out, log=log), cost)


def c_sys(sysn):
    return 2.0 if sysn == "3R" else 1.0


def main_runs(seeds):
    J = []
    for s in seeds:
        for sysn in ("2R", "3R"):
            for tr in ("gear", "coupled"):
                for m in ("EM-DeLaN", "QS-DeLaN", "BB"):
                    for se in ("I", "V"):
                        J.append(R(c_sys(sysn) * (1.5 if m == "BB" else 1.0),
                                   system=sysn, trans=tr, method=m, sensing=se, seed=s))
    return J


def ident_runs(seeds):
    J = []
    for s in seeds:
        for sysn in ("2R", "3R"):
            for a in ("comp", "none"):
                J.append(R(c_sys(sysn), system=sysn, trans="coupled", method="EM-DeLaN", sensing="V", seed=s, anchor=a))
            J.append(R(c_sys(sysn), system=sysn, trans="coupled", method="EM-DeLaN", sensing="I", seed=s, relgain=False))
    return J


def paper_extra_runs(seeds):
    J = []
    for s in seeds:
        for te in (0.2, 0.5, 1.0, 5.0, 10.0, 20.0):
            for m in ("EM-DeLaN", "QS-DeLaN"):
                J.append(R(1.0, system="2R", trans="coupled", method=m, sensing="V", seed=s, tau_e_ms=te, ood=False))
        for sysn in ("2R", "3R"):
            J.append(R(c_sys(sysn), system=sysn, trans="coupled", method="EM-DeLaN", sensing="I", seed=s, pointwise=True, ood=False))
        for w in (3, 10):
            J.append(R(1.0, system="2R", trans="coupled", method="EM-DeLaN", sensing="V", seed=s, sg_w=w, ood=False))
        for qn in (1e-4, 2e-3, 5e-3):
            J.append(R(1.0, system="2R", trans="coupled", method="EM-DeLaN", sensing="V", seed=s, q_abs=qn, ood=False))
    return J


def app_tasks(seeds):
    py = sys.executable
    return [S([py, "applications.py", sysn, "coupled", str(s)], f"app_results/{sysn}_coupled_{s}.json",
              f"logs/app_{sysn}_{s}.log", cost=6.0 * c_sys(sysn)) for s in seeds for sysn in ("2R", "3R")]


def exc_tasks(seeds):
    py = sys.executable
    return [S([py, "excitation.py", str(s)], f"app_results/excitation_3R_{s}.json", f"logs/exc_{s}.log", cost=6.0)
            for s in seeds]


def diag_tasks():
    py = sys.executable
    return [S([py, "diag_gain.py", "coul", "1"], "logs/diag_coul1.done", "logs/diag_coul1.log", cost=2.0),
            S([py, "diag_gain.py", "noise", "1"], "logs/diag_noise1.done", "logs/diag_noise1.log", cost=2.0)]


BIAS_VARIANTS = {            # name: (extra run() options, relative cost, long?)
    "base":        (dict(), 1.0, False),
    "iters10k":    (dict(iters=10000), 3.3, False),
    "iters30k":    (dict(iters=30000), 10.0, True),
    "width192":    (dict(size=192), 3.0, False),
    "pitchanchor": (dict(anchor_joint=1), 1.0, False),
    "data12":      (dict(n_train=12), 1.0, False),
    "oraclegain":  (dict(gam_oracle=True), 1.0, False),
    "combined":    (dict(iters=30000, size=192, n_train=12), 30.0, True),
}


def bias_runs(seeds_short, seeds_long):
    J = []
    for name, (kw, cost, long_) in BIAS_VARIANTS.items():
        for s in (seeds_long if long_ else seeds_short):
            for se in ("I", "V"):
                extra = {} if name == "base" else dict(ood=False)    # base = the main-benchmark run itself
                J.append(R(2.0 * cost, system="3R", trans="coupled", method="EM-DeLaN", sensing=se, seed=s,
                           **extra, **kw))
    return J


def data_tasks(tasks):
    """Simulated data sets needed by the training runs, generated once and in parallel before the runs
    (otherwise many workers would wait for the same data set)."""
    tr, te = {}, {}
    for kind, kw, _ in tasks:
        if kind != "run":
            continue
        tau = kw.get("tau_e_ms", 2.0)
        c = c_sys(kw["system"]) * 2.0
        tr[(kw["system"], kw["trans"], kw["seed"], tau, kw.get("n_train", 6))] = c
        te[(kw["system"], kw["trans"], tau)] = c
    J = [("train", dict(system=a, trans=b, seed=s, tau_e_ms=t, n_traj=n), c) for (a, b, s, t, n), c in tr.items()]
    J += [("test", dict(system=a, trans=b, tau_e_ms=t), c) for (a, b, t), c in te.items()]
    return J


BIAS2_VARIANTS = {          # round 2: is the gain bias caused by the signal processing?
    "exact":        dict(exact=True),                       # exact derivatives, no noise, no filtering
    "exact_oracle": dict(exact=True, gam_oracle=True),      # same, gains fixed at the true values
    "noisefree":    dict(q_abs=1e-9, i_rel=1e-9),           # filtered as usual, encoder/current noise removed
    "sg3":          dict(sg_w=3),                           # 7-sample derivative filter
    "sg10":         dict(sg_w=10),                          # 21-sample derivative filter
    "h5":           dict(h_I=5),                            # window of 5 samples
    "h20":          dict(h_I=20),                           # window of 20 samples
}


def bias2_runs(seeds):
    return [R(2.0, system="3R", trans="coupled", method="EM-DeLaN", sensing=se, seed=s, ood=False, **kw)
            for kw in BIAS2_VARIANTS.values() for s in seeds for se in ("I", "V")]


def iters_runs(seeds, iters=10000):
    J = []
    for s in seeds:
        for sysn in ("2R", "3R"):
            for tr in ("gear", "coupled"):
                for m in ("EM-DeLaN", "QS-DeLaN"):
                    for se in ("I", "V"):
                        J.append(R(c_sys(sysn) * iters / 3000, system=sysn, trans=tr, method=m, sensing=se,
                                   seed=s, iters=iters))
    return J


# ---------------------------------------------------------------------------- execution
def _work(task):
    kind, kw, cost = task
    t0 = time.time()
    try:
        if kind == "train":
            from exp import sim_cached, T_TRAIN
            sim_cached(kw["system"], kw["trans"], kw["seed"], "train", kw["n_traj"], T_TRAIN, tau_e_ms=kw["tau_e_ms"])
        elif kind == "test":
            from exp import test_sets
            test_sets(kw["system"], kw["trans"], kw["tau_e_ms"])
        elif kind == "run":
            from exp import run
            run(**kw)
        else:
            if not os.path.exists(os.path.join(ROOT, kw["out"])):
                with open(os.path.join(ROOT, kw["log"]), "w") as lf:
                    p = subprocess.run(kw["cmd"], cwd=ROOT, stdout=lf, stderr=subprocess.STDOUT)
                if p.returncode != 0:
                    return task, time.time() - t0, f"exit code {p.returncode}, see {kw['log']}"
                if kw["out"].endswith(".done"):
                    open(os.path.join(ROOT, kw["out"]), "w").write("ok\n")
        return task, time.time() - t0, None
    except Exception:
        return task, time.time() - t0, traceback.format_exc()


def execute(tasks, label):
    data = data_tasks(tasks)
    if data:
        execute_list(data, label + ", data generation")
    return execute_list(tasks, label)


def execute_list(tasks, label):
    tasks = sorted(tasks, key=lambda t: -t[2])          # longest first, so the tail stays short
    nw = int(os.environ.get("NWORK", ncpu()))
    print(f"== {label}: {len(tasks)} tasks on {nw} workers", flush=True)
    t0, nerr = time.time(), 0
    with mp.Pool(nw, maxtasksperchild=10) as pool:
        for k, (task, dt, err) in enumerate(pool.imap_unordered(_work, tasks)):
            nerr += err is not None
            what = " ".join(task[1]["cmd"][1:]) if task[0] == "sub" else (task[1] if task[0] == "run" else f"{task[0]} data {task[1]}")
            print(f"[{k + 1}/{len(tasks)}] {dt:7.1f}s  elapsed {(time.time() - t0) / 60:6.1f} min  {what}"
                  + (f"\n   ERROR: {err}" if err else ""), flush=True)
    print(f"== {label} finished in {(time.time() - t0) / 60:.1f} min, {nerr} errors", flush=True)
    return nerr


def check():
    """Quick test: gradient checks and two very short training runs. Takes 5-10 minutes, mostly for
    simulating the 2R and 3R data sets of seed 1, which are cached and reused by the later stages."""
    py = sys.executable
    print("== gradient checks (tests.py)", flush=True)
    subprocess.run([py, "tests.py"], cwd=ROOT, check=True)
    import exp
    exp.RESULTS = os.path.join(ROOT, "results_check"); os.makedirs(exp.RESULTS, exist_ok=True)
    for sysn, se in (("2R", "V"), ("3R", "I")):
        t0 = time.time()
        r = exp.run(sysn, "coupled", "EM-DeLaN", se, 1, iters=100, ood=False, tag="check_")
        print(f"   {sysn} {se}: 100 iterations in {r['train_time']:.1f} s (whole run {time.time() - t0:.1f} s), "
              f"velocity nRMSE {r['roll_id']['nrmse_xd']:.1f} % (large after 100 iterations, as expected)", flush=True)
    print(f"== check passed. CPU quota: {ncpu()} workers will be used.", flush=True)


if __name__ == "__main__":
    stage = sys.argv[1] if len(sys.argv) > 1 else "check"
    if stage == "check":
        check()
    elif stage == "repro":
        e = execute(main_runs(PAPER_SEEDS) + ident_runs(PAPER_SEEDS) + paper_extra_runs(PAPER_SEEDS)
                    + app_tasks(PAPER_SEEDS) + diag_tasks(), "repro phase 1 (training runs, applications)")
        e += execute(exc_tasks(PAPER_SEEDS) + [S([sys.executable, "example_em.py", "em_paper"], "logs/example.done",
                                                "logs/example.log", 2.0)], "repro phase 2 (excitation design, example)")
        sys.exit(1 if e else 0)
    elif stage == "seeds":
        sd = seeds_from(os.environ.get("EXTRA_SEEDS", "6-20"))
        e = execute(main_runs(sd) + ident_runs(sd) + app_tasks(sd), f"seeds phase 1 (seeds {sd[0]}-{sd[-1]})")
        e += execute(exc_tasks(sd), "seeds phase 2 (excitation design)")
        sys.exit(1 if e else 0)
    elif stage == "bias":
        e = execute(bias_runs(seeds_from(os.environ.get("BIAS_SEEDS", "1-10")),
                              seeds_from(os.environ.get("BIAS_SEEDS_LONG", "1-5"))), "gain-bias study")
        sys.exit(1 if e else 0)
    elif stage == "bias2":
        e = execute(bias2_runs(seeds_from(os.environ.get("BIAS_SEEDS", "1-10"))), "round 2: signal-processing bias test")
        sys.exit(1 if e else 0)
    elif stage == "iters10k":
        e = execute(iters_runs(seeds_from(os.environ.get("ITER_SEEDS", "1-20"))), "round 2: benchmark at 10,000 iterations")
        sys.exit(1 if e else 0)
    else:
        raise SystemExit(f"unknown stage {stage}")
