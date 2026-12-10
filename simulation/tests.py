"""Gradient and derivative checks for ad.py, RHPN and DeLaN models."""
import numpy as np, ad
from nets import RHPN, RHPNMech, DeLaNMech
rng = np.random.default_rng(0)
n = 3
x = rng.normal(size=(4, n)); xd = rng.normal(size=(4, n)); xdd = rng.normal(size=(4, n))
# 1) analytic input-derivative of RHPN vs finite differences
net = RHPN(rng, n, 4, 9)
y, dy = net(x)
num = np.zeros_like(dy.v)
for k in range(n):
    e = np.zeros(n); e[k] = 1e-6
    num[:, :, k] = (net(x + e)[0].v - net(x - e)[0].v) / 2e-6
print("RHPN dy/dx rel err", np.abs(num - dy.v).max() / np.abs(num).max())
# 2) parameter gradients of a loss through Coriolis/gravity, both mechanical models
for name, mech in [("RHPN", RHPNMech(rng, n, 9, 1.0, np.ones(n))), ("DeLaN", DeLaNMech(rng, n, 8, 1.0, np.ones(n)))]:
    def loss():
        M, c, g = mech.terms(x, xd)
        tau = ad.einsum("bij,bj->bi", M, xdd) + c + g
        return ad.vsum(ad.square(tau)) + ad.vsum(ad.lam_min(M))
    L = loss(); L.backward()
    errs = []
    for P in mech.params():
        if P.g is None:
            continue
        g = P.g.copy(); idx = np.unravel_index(np.argmax(np.abs(g)), g.shape); old = P.v[idx]
        P.v[idx] = old + 1e-6; lp = loss().v; P.v[idx] = old - 1e-6; lm = loss().v; P.v[idx] = old
        errs.append(abs((lp - lm) / 2e-6 - g[idx]) / (abs(g[idx]) + 1e-12)); P.g = None
    # 3) Coriolis term equals the Lagrangian expression: d/dt(M xd) - 1/2 d(xd^T M xd)/dx
    M, c, g = mech.terms(x, xd)
    eps = 1e-6
    Mp = mech.M_only(x + eps * xd).v; Mm = mech.M_only(x - eps * xd).v
    Mdot = (Mp - Mm) / (2 * eps)
    dT = np.zeros_like(x)
    for k in range(n):
        e = np.zeros(n); e[k] = eps
        dT[:, k] = 0.5 * (np.einsum("bi,bij,bj->b", xd, mech.M_only(x + e).v, xd)
                          - np.einsum("bi,bij,bj->b", xd, mech.M_only(x - e).v, xd)) / (2 * eps)
    c_ref = np.einsum("bij,bj->bi", Mdot, xd) - dT
    print(name, "max param-grad rel err %.1e" % max(errs), "Coriolis err %.1e" % (np.abs(c.v - c_ref).max() / np.abs(c_ref).max()))
