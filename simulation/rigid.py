"""Ground-truth robot + PMDC actuator models (batched NumPy).

Rigid-body dynamics use the recursive Newton-Euler algorithm with modified
(Craig) DH parameters. The inertia matrix is obtained by stacking unit-
acceleration RNEA calls into one batched call. A closed-form 2R model is
provided for speed and cross-checked against RNEA in tests.py.
"""
import numpy as np

G = 9.81


def _rot(alpha, theta):
    """MDH rotation of frame i in frame i-1 (batched over theta)."""
    ca, sa = np.cos(alpha), np.sin(alpha)
    ct, st = np.cos(theta), np.sin(theta)
    R = np.zeros(theta.shape + (3, 3))
    R[..., 0, 0] = ct
    R[..., 0, 1] = -st
    R[..., 1, 0] = st * ca
    R[..., 1, 1] = ct * ca
    R[..., 1, 2] = -sa
    R[..., 2, 0] = st * sa
    R[..., 2, 1] = ct * sa
    R[..., 2, 2] = ca
    return R


def _cross(a, b):
    if b.ndim == 1:
        b = b[None, :]
    if a.ndim == 1:
        a = a[None, :]
    return np.stack([a[:, 1] * b[:, 2] - a[:, 2] * b[:, 1],
                     a[:, 2] * b[:, 0] - a[:, 0] * b[:, 2],
                     a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]], axis=1)


def _rv(R, v):
    return (R * v[:, None, :]).sum(-1)


def _rtv(R, v):
    return (R * v[:, :, None]).sum(1)


class SerialRobot:
    """Rigid serial chain of revolute joints in MDH convention."""

    def __init__(self, name, alpha, a, d, mass, com, inertia, gravity_dir):
        self.name = name
        self.n = len(alpha)
        self.alpha = np.asarray(alpha, float)
        self.a = np.asarray(a, float)
        self.d = np.asarray(d, float)
        self.mass = np.asarray(mass, float)
        self.com = np.asarray(com, float)          # (n,3) in link frame
        self.inertia = np.asarray(inertia, float)  # (n,3,3) about COM
        self.gvec = G * np.asarray(gravity_dir, float)  # gravity acceleration in base frame
        # origin of frame i expressed in frame i-1
        self.P = np.stack([self.a, -np.sin(self.alpha) * self.d, np.cos(self.alpha) * self.d], axis=1)
        self.payload = 0.0  # extra point mass at last-link COM (OOD tests)

    def copy_with_payload(self, extra_mass):
        import copy
        r = copy.deepcopy(self)
        r.mass = r.mass.copy()
        r.mass[-1] += extra_mass
        return r

    def rnea(self, q, qd, qdd, gravity=True):
        """Batched RNEA. q,qd,qdd: (B,n). Returns joint torques (B,n)."""
        B, n = q.shape
        w = np.zeros((B, 3))
        wd = np.zeros((B, 3))
        vd = np.tile(-self.gvec if gravity else np.zeros(3), (B, 1))
        Rs, F, Nn = [], [], []
        for i in range(n):
            R = _rot(self.alpha[i], q[:, i])
            P = self.P[i]
            vd_prev = vd + _cross(wd, P) + _cross(w, _cross(w, P))
            Rtw = _rtv(R, w)
            w = Rtw.copy(); w[:, 2] += qd[:, i]
            wd_new = _rtv(R, wd)
            wd_new[:, 0] += Rtw[:, 1] * qd[:, i]
            wd_new[:, 1] -= Rtw[:, 0] * qd[:, i]
            wd_new[:, 2] += qdd[:, i]
            wd = wd_new
            vd = _rtv(R, vd_prev)
            c = self.com[i]
            vdc = _cross(wd, c) + _cross(w, _cross(w, c)) + vd
            I = self.inertia[i]
            F.append(self.mass[i] * vdc)
            Nn.append(wd @ I.T + _cross(w, w @ I.T))
            Rs.append(R)
        f = np.zeros((B, 3)); nmom = np.zeros((B, 3)); tau = np.zeros((B, n))
        for i in reversed(range(n)):
            c = self.com[i]
            if i == n - 1:
                f = F[i].copy()
                nmom = Nn[i] + _cross(c, F[i])
            else:
                Rn_ = Rs[i + 1]
                Rf = _rv(Rn_, f); Rn = _rv(Rn_, nmom)
                nmom = Nn[i] + Rn + _cross(c, F[i]) + _cross(self.P[i + 1], Rf)
                f = Rf + F[i]
            tau[:, i] = nmom[:, 2]
        return tau

    def mass_matrix(self, q):
        B, n = q.shape
        qq = np.repeat(q, n, axis=0)
        acc = np.tile(np.eye(n), (B, 1))
        cols = self.rnea(qq, np.zeros_like(qq), acc, gravity=False)
        return cols.reshape(B, n, n).transpose(0, 2, 1)

    def bias(self, q, qd):
        return self.rnea(q, qd, np.zeros_like(q), gravity=True)

    def gravity(self, q):
        return self.rnea(q, np.zeros_like(q), np.zeros_like(q), gravity=True)

    def M_h(self, q, qd):
        B, n = q.shape
        qq = np.repeat(q, n, axis=0)
        cols = self.rnea(qq, np.zeros_like(qq), np.tile(np.eye(n), (B, 1)), gravity=False)
        h = self.rnea(q, qd, np.zeros_like(q), gravity=True)
        return cols.reshape(B, n, n).transpose(0, 2, 1), h


class Planar2R:
    """Closed-form 2R arm in a vertical plane; q measured from horizontal."""

    def __init__(self, m, l, I):
        self.name = "2R"
        self.n = 2
        self.m = np.asarray(m, float)
        self.l = np.asarray(l, float)
        self.c = 0.5 * self.l
        self.I = np.asarray(I, float)  # about COM, z-axis

    def copy_with_payload(self, extra_mass):
        """Point mass at the tip of link 2."""
        import copy
        r = copy.deepcopy(self)
        m2, c2, I2, l2 = r.m[1], r.c[1], r.I[1], r.l[1]
        mt = m2 + extra_mass
        cn = (m2 * c2 + extra_mass * l2) / mt
        In = I2 + m2 * (c2 - cn) ** 2 + extra_mass * (l2 - cn) ** 2
        r.m = r.m.copy(); r.c = r.c.copy(); r.I = r.I.copy()
        r.m[1], r.c[1], r.I[1] = mt, cn, In
        return r

    def M_h(self, q, qd):
        m1, m2 = self.m
        l1 = self.l[0]
        c1, c2 = self.c
        I1, I2 = self.I
        c = np.cos(q[:, 1]); s = np.sin(q[:, 1])
        B = q.shape[0]
        M = np.empty((B, 2, 2))
        M[:, 0, 0] = I1 + I2 + m1 * c1 ** 2 + m2 * (l1 ** 2 + c2 ** 2 + 2 * l1 * c2 * c)
        M[:, 0, 1] = M[:, 1, 0] = I2 + m2 * (c2 ** 2 + l1 * c2 * c)
        M[:, 1, 1] = I2 + m2 * c2 ** 2
        hh = m2 * l1 * c2 * s
        h = np.empty((B, 2))
        h[:, 0] = -hh * (2 * qd[:, 0] * qd[:, 1] + qd[:, 1] ** 2)
        h[:, 1] = hh * qd[:, 0] ** 2
        c1q = np.cos(q[:, 0]); c12 = np.cos(q[:, 0] + q[:, 1])
        h[:, 0] += G * ((m1 * c1 + m2 * l1) * c1q + m2 * c2 * c12)
        h[:, 1] += G * m2 * c2 * c12
        return M, h

    def mass_matrix(self, q):
        return self.M_h(q, np.zeros_like(q))[0]

    def gravity(self, q):
        return self.M_h(q, np.zeros_like(q))[1]


def rod_inertia(m, length, axis=0, r=0.03):
    """Inertia of a slender cylinder of given length along `axis`."""
    I = np.zeros((3, 3))
    It = m * (3 * r ** 2 + length ** 2) / 12.0
    Ia = 0.5 * m * r ** 2
    for k in range(3):
        I[k, k] = Ia if k == axis else It
    return I


