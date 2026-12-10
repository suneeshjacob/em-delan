"""Mechanical models with analytic input derivatives: RHPN (learned-frequency harmonic
product network), DeLaN-style MLP-Cholesky model, and a plain MLP for black boxes."""
import numpy as np
import ad
from ad import Var


def _sym_basis(n):
    """Symmetric unit matrices E_t for the upper-triangular entries (diagonal first)."""
    E = []
    for r in range(n):
        Z = np.zeros((n, n)); Z[r, r] = 1.0; E.append(Z)
    for r in range(n):
        for c in range(r + 1, n):
            Z = np.zeros((n, n)); Z[r, c] = Z[c, r] = 1.0; E.append(Z)
    return np.stack(E)


class RHPN:
    """Robot harmonic product network.

    Branch  B(x) = b + a^T x + sum_k alpha_k sin(w_k^T x + phi_k), trainable w_k.
    Blocks are products of 1, 2 or 3 branches (orders cycle 1,2,3); outputs are linear
    combinations of block values. Outputs and their x-derivatives are returned together.
    """

    def __init__(self, rng, n, n_out, n_blocks, K=6, freq_init_scale=1.0):
        self.n, self.K = n, K
        orders = [1 + (j % 3) for j in range(n_blocks)]
        self.groups = []
        dirs = [s * np.eye(n)[i] for i in range(n) for s in (1, -1)]
        dirs += [np.eye(n)[i] + s * np.eye(n)[j] for i in range(n) for j in range(i + 1, n) for s in (1, -1)]
        dirs = np.array(dirs)
        for r in (1, 2, 3):
            nb = orders.count(r)
            if nb == 0:
                continue
            w0 = dirs[rng.integers(0, len(dirs), (nb, r, K))] * freq_init_scale
            w0 = w0 + 0.015 * rng.standard_normal(w0.shape)
            g = dict(r=r, nb=nb,
                     b=ad.param(np.ones((nb, r))),
                     a=ad.param(0.1 * rng.standard_normal((nb, r, n))),
                     al=ad.param(0.3 * rng.standard_normal((nb, r, K))),
                     w=ad.param(w0),
                     ph=ad.param(rng.uniform(0, 2 * np.pi, (nb, r, K))))
            self.groups.append(g)
        self.W = ad.param(rng.standard_normal((n_blocks, n_out)) / np.sqrt(n_blocks))
        self.b0 = ad.param(np.zeros(n_out))

    def params(self):
        p = [self.W, self.b0]
        for g in self.groups:
            p += [g["b"], g["a"], g["al"], g["w"], g["ph"]]
        return p

    def nparams(self):
        return int(sum(p.v.size for p in self.params()))

    def frequencies(self):
        return np.concatenate([g["w"].v.reshape(-1, self.n) for g in self.groups])

    def __call__(self, x):
        B = x.shape[0]
        zs, dzs = [], []
        for g in self.groups:
            r, nb = g["r"], g["nb"]
            ph = ad.einsum("bn,jrkn->bjrk", x, g["w"]) + g["ph"]
            S, Cc = ad.sin(ph), ad.cos(ph)
            Bv = g["b"] + ad.einsum("bn,jrn->bjr", x, g["a"]) + ad.vsum(g["al"] * S, axis=3)
            dB = g["a"] + ad.einsum("bjrk,jrkn->bjrn", g["al"] * Cc, g["w"])
            br = [Bv[:, :, s] for s in range(r)]
            dbr = [dB[:, :, s, :] for s in range(r)]
            if r == 1:
                P, dP = br[0], dbr[0]
            elif r == 2:
                P = br[0] * br[1]
                dP = ad.reshape(br[1], (B, nb, 1)) * dbr[0] + ad.reshape(br[0], (B, nb, 1)) * dbr[1]
            else:
                p01, p02, p12 = br[0] * br[1], br[0] * br[2], br[1] * br[2]
                P = p01 * br[2]
                dP = (ad.reshape(p12, (B, nb, 1)) * dbr[0] + ad.reshape(p02, (B, nb, 1)) * dbr[1]
                      + ad.reshape(p01, (B, nb, 1)) * dbr[2])
            zs.append(P); dzs.append(dP)
        z = ad.concat(zs, 1)
        dz = ad.concat(dzs, 1)
        y = ad.einsum("bj,jo->bo", z, self.W) + self.b0
        dy = ad.einsum("bjn,jo->bon", dz, self.W)
        return y, dy


class RHPNMech:
    """Lagrangian model with direct-entry RHPN inertia and RHPN potential (RHPN paper, Sec. 3.2)."""

    def __init__(self, rng, n, n_blocks, beta, tau_scale, freq_init_scale=1.0):
        self.n = n
        self.m = n * (n + 1) // 2
        self.net = RHPN(rng, n, self.m + 1, n_blocks, freq_init_scale=freq_init_scale)
        self.E = _sym_basis(n)
        self.beta = beta
        self.sM = beta
        self.sV = float(np.mean(tau_scale))

    def params(self):
        return self.net.params()

    def nparams(self):
        return self.net.nparams()

    def terms(self, x, xd):
        n, m = self.n, self.m
        y, dy = self.net(x)
        M = ad.einsum("bm,mrc->brc", y[:, :m], self.E) * self.sM + self.beta * np.eye(n)
        dM = ad.einsum("bmk,mrc->brck", dy[:, :m, :], self.E) * self.sM
        g = dy[:, m, :] * self.sV
        c = coriolis(dM, xd)
        return M, c, g

    def M_only(self, x):
        y, _ = self.net(x)
        return ad.einsum("bm,mrc->brc", y[:, :self.m], self.E) * self.sM + self.beta * np.eye(self.n)


def coriolis(dM, xd):
    Md = ad.einsum("bijk,bk->bij", dM, xd)
    t = ad.einsum("bijk,bj->bik", dM, xd)
    return ad.einsum("bij,bj->bi", Md, xd) - 0.5 * ad.einsum("bi,bik->bk", xd, t)


# ---------------------------------------------------------------------------
def _glorot(rng, a, b):
    return rng.normal(0, np.sqrt(2.0 / (a + b)), (a, b))


class MLP:
    def __init__(self, rng, sizes):
        self.W = [ad.param(_glorot(rng, a, b)) for a, b in zip(sizes[:-1], sizes[1:])]
        self.b = [ad.param(np.zeros(b)) for b in sizes[1:]]

    def params(self):
        return self.W + self.b

    def nparams(self):
        return int(sum(p.v.size for p in self.params()))

    def __call__(self, x, dx=None):
        h, dh = x, dx
        L = len(self.W)
        for k in range(L):
            z = ad.einsum("bi,ih->bh", h, self.W[k]) + self.b[k]
            dz = None if dh is None else ad.einsum("bin,ih->bhn", dh, self.W[k])
            if k < L - 1:
                a = ad.tanh(z)
                if dz is not None:
                    s = 1.0 - a * a
                    dh = dz * ad.reshape(s, s.shape + (1,))
                h = a
            else:
                h, dh = z, dz
        return h, dh


class DeLaNMech:
    """DeLaN: M = L L^T + eps I from an MLP Cholesky factor, MLP potential; input x (raw)."""

    def __init__(self, rng, n, hidden, beta, tau_scale):
        self.n = n
        m = n * (n + 1) // 2
        self.Lnet = MLP(rng, [n, hidden, hidden, m])
        self.Vnet = MLP(rng, [n, hidden, hidden, 1])
        self.sL = np.sqrt(2 * beta)
        self.sV = float(np.mean(tau_scale))
        self.eps = 1e-3 * beta
        S = np.zeros((m, n, n)); k = 0
        for r in range(n):
            S[k, r, r] = 1.0; k += 1
        for r in range(n):
            for c in range(r):
                S[k, r, c] = 1.0; k += 1
        self.S = S

    def params(self):
        return self.Lnet.params() + self.Vnet.params()

    def nparams(self):
        return self.Lnet.nparams() + self.Vnet.nparams()

    def _L(self, x, need_d):
        n = self.n
        B = x.shape[0]
        dx = np.broadcast_to(np.eye(n), (B, n, n)).copy() if need_d else None
        lo, dlo = self.Lnet(x, dx)
        raw = lo[:, :n]
        diag = ad.softplus(raw + 0.5) * self.sL
        lflat = ad.concat([diag, lo[:, n:] * self.sL], 1) if n > 1 else diag
        Lm = ad.einsum("bm,mrc->brc", lflat, self.S)
        dLm = None
        if need_d:
            sig = ad.sigmoid(raw + 0.5) * self.sL
            dd = dlo[:, :n, :] * ad.reshape(sig, sig.shape + (1,))
            dl = ad.concat([dd, dlo[:, n:, :] * self.sL], 1) if n > 1 else dd
            dLm = ad.einsum("bmk,mrc->brck", dl, self.S)
        return Lm, dLm

    def terms(self, x, xd):
        n = self.n
        B = x.shape[0]
        Lm, dL = self._L(x, True)
        M = ad.einsum("bij,bkj->bik", Lm, Lm) + self.eps * np.eye(n)
        A = ad.einsum("bijk,blj->bilk", dL, Lm)
        dM = A + ad.swapaxes(A, 1, 2)
        _, dV = self.Vnet(x, np.broadcast_to(np.eye(n), (B, n, n)).copy())
        g = dV[:, 0, :] * self.sV
        return M, coriolis(dM, xd), g

    def M_only(self, x):
        Lm, _ = self._L(x, False)
        return ad.einsum("bij,bkj->bik", Lm, Lm) + self.eps * np.eye(self.n)
