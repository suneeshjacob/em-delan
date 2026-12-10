"""Voltage-driven robots in motor coordinates with unknown linear transmissions.

Motor angles q (encoders on the motor shafts) drive the joint angles through
theta = A q, A = C diag(1/N), with C a coupling matrix (identity for plain gears).
Each joint motor is a PMDC machine:  L di/dt + R i + Ke qd = v,  motor torque eta*Kt*i.
Motor-coordinate dynamics:  M_q qdd + A^T h(theta, thetad) + f_m(qd) = eta*Kt*i,
with M_q = A^T M(theta) A + diag(Jm). Friction acts on the motor side (gearbox).
"""
import numpy as np
from rigid import Planar2R, SerialRobot, rod_inertia


class Motors:
    def __init__(self, R, tau_e, Kt, Jm, b, fc, eta, coul_w=0.25, Vmax=24.0):
        self.R = np.asarray(R, float)
        self.L = self.R * np.asarray(tau_e, float)
        self.Kt = np.asarray(Kt, float)
        self.Ke = self.Kt.copy()               # SI reciprocity of an ideal PMDC motor
        self.Jm = np.asarray(Jm, float)
        self.b = np.asarray(b, float)          # motor-side viscous friction (N m s/rad)
        self.fc = np.asarray(fc, float)        # motor-side Coulomb friction (N m)
        self.eta = np.asarray(eta, float)      # gearbox efficiency (torque loss factor)
        self.coul_w = coul_w                   # Coulomb transition width (rad/s, motor)
        self.Vmax = Vmax


class MotorPlant:
    def __init__(self, name, robot, motors, N, C, ctrl, components):
        self.name = name
        self.robot = robot
        self.mot = motors
        self.n = robot.n
        self.N = np.asarray(N, float)
        self.C = np.asarray(C, float)
        self.A = self.C @ np.diag(1.0 / self.N)
        self.Ainv = np.linalg.inv(self.A)
        self.Cinv = np.linalg.inv(self.C)
        self.ctrl = ctrl
        self.components = components  # dynamically coupled joint groups (for anchoring)

    def Mq(self, q):
        th = q @ self.A.T
        M = self.robot.mass_matrix(th)
        return np.einsum("ki,bkl,lj->bij", self.A, M, self.A) + np.diag(self.mot.Jm)

    def deriv(self, x, v, Rscale=1.0, payload_robot=None, tau_ext=None):
        """tau_ext: external torque on the motor side (B, n), e.g. A^T times a joint torque."""
        n = self.n
        q, qd, i = x[:, :n], x[:, n:2 * n], x[:, 2 * n:]
        m = self.mot
        rob = payload_robot or self.robot
        th, thd = q @ self.A.T, qd @ self.A.T
        M, h = rob.M_h(th, thd)
        Mq = np.einsum("ki,bkl,lj->bij", self.A, M, self.A) + np.diag(m.Jm)
        hq = h @ self.A
        tau = m.eta * m.Kt * i
        tf = m.b * qd + m.fc * np.tanh(qd / m.coul_w)
        rhs = tau - hq - tf + (0.0 if tau_ext is None else tau_ext)
        qdd = np.linalg.solve(Mq, rhs[..., None])[..., 0]
        di = (v - m.R * Rscale * i - m.Ke * qd) / m.L
        return np.concatenate([qd, qdd, di], 1), tau

    def inverse_q(self, q, qd, qdd):
        """True motor-side torque eta*Kt*i needed for the motion (no external torque)."""
        m = self.mot
        th, thd = q @ self.A.T, qd @ self.A.T
        M, h = self.robot.M_h(th, thd)
        Mq = np.einsum("ki,bkl,lj->bij", self.A, M, self.A) + np.diag(m.Jm)
        tf = m.b * qd + m.fc * np.tanh(qd / m.coul_w)
        return np.einsum("bij,bj->bi", Mq, qdd) + h @ self.A + tf

    def tau_m(self):
        """Motor electromechanical time constants R J_eff/(eta Kt Ke) at the nominal pose."""
        q0 = self.Ainv @ self.ctrl["qc"]
        J = np.diag(self.Mq(q0[None])[0])
        m = self.mot
        return m.R * J / (m.eta * m.Kt * m.Ke)


# ---------------------------------------------------------------------------
def _ctrl(Kp, Kd, qc, amp, exc_amp):
    return dict(Kp=np.array(Kp, float), Kd=np.array(Kd, float), qc=np.array(qc, float),
                amp=np.array(amp, float), exc_amp=np.array(exc_amp, float))


def make_2r(trans="gear", tau_e_ms=2.0):
    m = [2.0, 1.0]; l = [0.4, 0.3]
    robot = Planar2R(m, l, [m[0] * l[0] ** 2 / 12, m[1] * l[1] ** 2 / 12])
    N = np.array([50.0, 30.0])
    jb, jfc = np.array([0.15, 0.08]), np.array([0.25, 0.12])   # joint-side equivalents
    mot = Motors(R=[1.5, 1.5], tau_e=[tau_e_ms * 1e-3] * 2, Kt=[0.05, 0.05], Jm=[1e-5, 1e-5],
                 b=jb / N ** 2, fc=jfc / N, eta=[0.9, 0.8])
    C = np.eye(2) if trans == "gear" else np.array([[1.0, 0.0], [0.6, 1.3]])
    ctrl = _ctrl([30, 20], [1.0, 0.5], [-np.pi / 2, 0.0], [0.9, 1.0], [2.0, 1.5])
    return MotorPlant(f"2R-{trans}", robot, mot, N, C, ctrl, [[0, 1]])


def make_3r(trans="gear", tau_e_ms=2.0):
    l2, l3 = 0.35, 0.30
    robot = SerialRobot("3R", [0.0, np.pi / 2, 0.0], [0.0, 0.0, l2], [0.0, 0.0, 0.0],
                        [2.5, 1.8, 1.0], [[0, 0, -0.05], [l2 / 2, 0, 0], [l3 / 2, 0, 0]],
                        [np.diag([0.012, 0.012, 0.008]), rod_inertia(1.8, l2), rod_inertia(1.0, l3)],
                        gravity_dir=[0, 0, -1])
    N = np.array([50.0, 60.0, 40.0])
    jb, jfc = np.array([0.10, 0.15, 0.08]), np.array([0.20, 0.30, 0.15])
    mot = Motors(R=[1.2, 1.2, 1.5], tau_e=[tau_e_ms * 1e-3] * 3, Kt=[0.06, 0.06, 0.05],
                 Jm=[1.2e-5, 1.2e-5, 1.0e-5], b=jb / N ** 2, fc=jfc / N, eta=[0.9, 0.85, 0.8])
    C = np.eye(3) if trans == "gear" else np.array([[1.0, 0, 0], [0, 1.0, 0], [0, 0.6, 1.3]])
    ctrl = _ctrl([25, 35, 25], [1.0, 1.0, 0.6], [0.0, 0.3, -0.6], [1.0, 0.6, 0.8], [2.0, 2.0, 1.5])
    # one coupled group: the yaw inertia M_11 depends on the pitch angles (centrifugal coupling)
    return MotorPlant(f"3R-{trans}", robot, mot, N, C, ctrl, [[0, 1, 2]])


SYSTEMS = {"2R": make_2r, "3R": make_3r}


# ---------------------------------------------------------------------------
def reference(rng, T, Ts, ctrl, n, n_comp=4, fmax=0.5, freq_scale=1.0):
    t = np.arange(int(round(T / Ts)) + 1) * Ts
    th = np.tile(ctrl["qc"], (len(t), 1)).astype(float)
    thd = np.zeros_like(th)
    for j in range(n):
        f = rng.uniform(0.05, fmax, n_comp) * freq_scale
        ph = rng.uniform(0, 2 * np.pi, n_comp)
        a = rng.uniform(0.5, 1.0, n_comp); a = a / a.sum() * ctrl["amp"][j]
        for k in range(n_comp):
            th[:, j] += a[k] * np.sin(2 * np.pi * f[k] * t + ph[k])
            thd[:, j] += a[k] * 2 * np.pi * f[k] * np.cos(2 * np.pi * f[k] * t + ph[k])
    return th, thd


def multisine(rng, T, Ts, amp, n, freq_scale=1.0):
    K = int(round(T / Ts)) + 1
    t = np.arange(K) * Ts
    out = np.zeros((K, n))
    fr = np.geomspace(1.0, 40.0, 20) * freq_scale
    for j in range(n):
        x = np.zeros(K)
        for f in fr:
            x += np.sin(2 * np.pi * f * t + rng.uniform(0, 2 * np.pi))
        out[:, j] = (amp[j] / np.sqrt(2)) * x / np.std(x)
    return out


def rk4(plant, x, v, h, **kw):
    k1, _ = plant.deriv(x, v, **kw)
    k2, _ = plant.deriv(x + 0.5 * h * k1, v, **kw)
    k3, _ = plant.deriv(x + 0.5 * h * k2, v, **kw)
    k4, _ = plant.deriv(x + h * k3, v, **kw)
    return x + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)


def simulate(plant, rng, n_traj, T=10.0, Ts=1e-3, exc_scale=1.0, freq_scale=1.0, Rscale=1.0,
             payload=0.0, T_warm=1.0, amp_scale=1.0, ref_fmax=0.5):
    """Closed-loop voltage-driven simulation; PD on joint error mapped through C^-1."""
    n, m, c = plant.n, plant.mot, dict(plant.ctrl)
    c["amp"] = c["amp"] * np.asarray(amp_scale, float)
    Kw = int(round(T_warm / Ts)); T = T + T_warm; K = int(round(T / Ts))
    sub = int(np.ceil(Ts / min(Ts / 4, 0.4 * float(np.min(m.L / m.R)))))
    h = Ts / sub
    refs = [reference(rng, T, Ts, c, n, fmax=ref_fmax, freq_scale=freq_scale) for _ in range(n_traj)]
    thr = np.stack([r[0] for r in refs]); thdr = np.stack([r[1] for r in refs])
    vex = np.stack([multisine(rng, T, Ts, c["exc_amp"] * exc_scale, n, freq_scale) for _ in range(n_traj)])
    prob = plant.robot.copy_with_payload(payload) if payload else None
    q = thr[:, 0] @ plant.Ainv.T; qd = thdr[:, 0] @ plant.Ainv.T
    x = np.concatenate([q, qd, np.zeros((n_traj, n))], 1)
    X = np.zeros((n_traj, K + 1, 3 * n)); V = np.zeros((n_traj, K + 1, n)); TAU = np.zeros_like(V)
    for k in range(K + 1):
        q, qd = x[:, :n], x[:, n:2 * n]
        eth = thr[:, k] - q @ plant.A.T
        ethd = thdr[:, k] - qd @ plant.A.T
        v = c["Kp"] * (eth @ plant.Cinv.T) + c["Kd"] * (ethd @ plant.Cinv.T) + vex[:, k]
        v = np.clip(v, -m.Vmax, m.Vmax)
        if k == 0:
            x[:, 2 * n:] = (v - m.Ke * qd) / (m.R * Rscale)
        X[:, k] = x; V[:, k] = v
        _, tau = plant.deriv(x, v, Rscale=Rscale, payload_robot=prob)
        TAU[:, k] = tau
        if k == K:
            break
        for _ in range(sub):
            x = rk4(plant, x, v, h, Rscale=Rscale, payload_robot=prob)
        if not np.all(np.isfinite(x)):
            raise FloatingPointError("simulation diverged")
    X, V, TAU = X[:, Kw:], V[:, Kw:], TAU[:, Kw:]
    return dict(q=X[:, :, :n], qd=X[:, :, n:2 * n], i=X[:, :, 2 * n:], v=V, tau=TAU, Ts=Ts, n=n)


def add_noise(d, rng, q_abs=5e-4, i_rel=0.01, v_rel=0.005):
    out = dict(d)
    n = d["n"]
    out["q_m"] = d["q"] + q_abs * rng.standard_normal(d["q"].shape)
    out["i_m"] = d["i"] + i_rel * d["i"].reshape(-1, n).std(0) * rng.standard_normal(d["i"].shape)
    out["v_m"] = d["v"] + v_rel * d["v"].reshape(-1, n).std(0) * rng.standard_normal(d["v"].shape)
    return out
