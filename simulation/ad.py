"""Minimal reverse-mode automatic differentiation on NumPy arrays.

Only the operations needed by EM-DeLaN are implemented. Every op is batched
and NumPy-vectorised; the tape is a DAG of `Var` nodes built on the fly.
Gradients are verified against finite differences in `tests.py`.
"""
import numpy as np

_GRAD_ENABLED = [True]


class no_grad:
    def __enter__(self):
        self.prev = _GRAD_ENABLED[0]
        _GRAD_ENABLED[0] = False

    def __exit__(self, *a):
        _GRAD_ENABLED[0] = self.prev


class Var:
    __slots__ = ("v", "g", "parents", "bw", "req")
    __array_priority__ = 1000

    def __init__(self, v, parents=(), bw=None, req=False):
        self.v = np.asarray(v, dtype=np.float64)
        self.g = None
        self.req = req or (_GRAD_ENABLED[0] and any(p.req for p in parents))
        self.parents = parents if self.req else ()
        self.bw = bw if self.req else None

    shape = property(lambda s: s.v.shape)
    ndim = property(lambda s: s.v.ndim)

    def __add__(s, o): return add(s, o)
    __radd__ = __add__
    def __sub__(s, o): return sub(s, o)
    def __rsub__(s, o): return sub(o, s)
    def __mul__(s, o): return mul(s, o)
    __rmul__ = __mul__
    def __truediv__(s, o): return div(s, o)
    def __rtruediv__(s, o): return div(o, s)
    def __neg__(s): return mul(s, -1.0)
    def __getitem__(s, idx): return getitem(s, idx)

    def backward(self, grad=None):
        order, seen = [], set()

        def visit(n):
            stack = [(n, False)]
            while stack:
                node, done = stack.pop()
                if done:
                    order.append(node)
                    continue
                if id(node) in seen:
                    continue
                seen.add(id(node))
                stack.append((node, True))
                for p in node.parents:
                    if p.req and id(p) not in seen:
                        stack.append((p, False))
        visit(self)
        self.g = np.ones_like(self.v) if grad is None else grad
        for node in reversed(order):
            if node.bw is not None and node.g is not None:
                gs = node.bw(node.g)
                for p, gp in zip(node.parents, gs):
                    if p.req and gp is not None:
                        p.g = gp if p.g is None else p.g + gp
                # free intermediate memory
                if node.parents:
                    node.g = None


def param(x):
    return Var(np.array(x, dtype=np.float64), req=True)


def _v(x):
    return x.v if isinstance(x, Var) else np.asarray(x, dtype=np.float64)


def _w(x):
    return x if isinstance(x, Var) else Var(x)


def unbroadcast(g, shape):
    while g.ndim > len(shape):
        g = g.sum(axis=0)
    for ax, s in enumerate(shape):
        if s == 1 and g.shape[ax] != 1:
            g = g.sum(axis=ax, keepdims=True)
    return g


def add(a, b):
    a, b = _w(a), _w(b)
    return Var(a.v + b.v, (a, b), lambda g: (unbroadcast(g, a.shape), unbroadcast(g, b.shape)))


def sub(a, b):
    a, b = _w(a), _w(b)
    return Var(a.v - b.v, (a, b), lambda g: (unbroadcast(g, a.shape), unbroadcast(-g, b.shape)))


def mul(a, b):
    a, b = _w(a), _w(b)
    return Var(a.v * b.v, (a, b),
               lambda g: (unbroadcast(g * b.v, a.shape), unbroadcast(g * a.v, b.shape)))


def div(a, b):
    a, b = _w(a), _w(b)
    return Var(a.v / b.v, (a, b),
               lambda g: (unbroadcast(g / b.v, a.shape), unbroadcast(-g * a.v / b.v ** 2, b.shape)))


def einsum(spec, a, b):
    a, b = _w(a), _w(b)
    ins, out = spec.split("->")
    sa, sb = ins.split(",")
    for c in sa:
        assert c in out or c in sb, spec
    for c in sb:
        assert c in out or c in sa, spec
    val = _es(spec, a.v, b.v)
    return Var(val, (a, b), lambda g: (_es(f"{out},{sb}->{sa}", g, b.v) if a.req else None,
                                         _es(f"{out},{sa}->{sb}", g, a.v) if b.req else None))


_FAST = {
    "bi,ih->bh": lambda x, y: x @ y,
    "bh,ih->bi": lambda x, y: x @ y.T,
    "bh,bi->ih": lambda x, y: y.T @ x,
    "bin,ih->bhn": lambda x, y: np.matmul(y.T, x),
    "bhn,ih->bin": lambda x, y: np.matmul(y, x),
    "bhn,bin->ih": lambda x, y: np.tensordot(y, x, axes=([0, 2], [0, 2])),
}


def _es(spec, x, y):
    f = _FAST.get(spec)
    if f is not None:
        return f(x, y)
    return np.einsum(spec, x, y, optimize=len(spec) > 18)


def tanh(a):
    a = _w(a)
    t = np.tanh(a.v)
    return Var(t, (a,), lambda g: (g * (1 - t * t),))


def sin(a):
    a = _w(a)
    c = np.cos(a.v)
    return Var(np.sin(a.v), (a,), lambda g: (g * c,))


def cos(a):
    a = _w(a)
    sn = np.sin(a.v)
    return Var(np.cos(a.v), (a,), lambda g: (-g * sn,))


def relu(a):
    a = _w(a)
    m = a.v > 0
    return Var(a.v * m, (a,), lambda g: (g * m,))


def lam_min(A):
    """Smallest eigenvalue of batched symmetric matrices (B,n,n) -> (B,)."""
    A = _w(A)
    w, U = np.linalg.eigh(A.v)
    u = U[..., :, 0]
    return Var(w[..., 0], (A,), lambda g: (g[..., None, None] * u[..., :, None] * u[..., None, :],))


def exp(a):
    a = _w(a)
    e = np.exp(a.v)
    return Var(e, (a,), lambda g: (g * e,))


def softplus(a):
    a = _w(a)
    x = a.v
    val = np.logaddexp(0.0, x)
    sig = 0.5 * (1 + np.tanh(0.5 * x))
    return Var(val, (a,), lambda g: (g * sig,))


def sigmoid(a):
    a = _w(a)
    s = 0.5 * (1 + np.tanh(0.5 * a.v))
    return Var(s, (a,), lambda g: (g * s * (1 - s),))


def square(a):
    a = _w(a)
    return Var(a.v ** 2, (a,), lambda g: (2 * g * a.v,))


def vsum(a, axis=None, keepdims=False):
    a = _w(a)
    val = a.v.sum(axis=axis, keepdims=keepdims)

    def bw(g):
        if axis is not None and not keepdims:
            g = np.expand_dims(g, axis)
        return (np.broadcast_to(g, a.shape).copy(),)
    return Var(val, (a,), bw)


def mean(a, axis=None):
    a = _w(a)
    n = a.v.size if axis is None else a.shape[axis]
    return mul(vsum(a, axis), 1.0 / n)


def getitem(a, idx):
    a = _w(a)

    def bw(g):
        z = np.zeros_like(a.v)
        np.add.at(z, idx, g)
        return (z,)
    return Var(a.v[idx], (a,), bw)


def reshape(a, shape):
    a = _w(a)
    return Var(a.v.reshape(shape), (a,), lambda g: (g.reshape(a.shape),))


def swapaxes(a, i, j):
    a = _w(a)
    return Var(np.swapaxes(a.v, i, j), (a,), lambda g: (np.swapaxes(g, i, j),))


def concat(xs, axis):
    xs = [_w(x) for x in xs]
    sizes = np.cumsum([x.shape[axis] for x in xs])[:-1]

    def bw(g):
        return tuple(np.split(g, sizes, axis=axis))
    return Var(np.concatenate([x.v for x in xs], axis=axis), tuple(xs), bw)


def stack(xs, axis):
    xs = [_w(x) for x in xs]

    def bw(g):
        return tuple(np.take(g, k, axis=axis) for k in range(len(xs)))
    return Var(np.stack([x.v for x in xs], axis=axis), tuple(xs), bw)


def solve(A, b):
    """Batched solve A x = b with A (B,n,n), b (B,n)."""
    A, b = _w(A), _w(b)
    x = np.linalg.solve(A.v, b.v[..., None])[..., 0]

    def bw(g):
        gb = np.linalg.solve(np.swapaxes(A.v, -1, -2), g[..., None])[..., 0]
        gA = -gb[..., :, None] * x[..., None, :]
        return gA, gb
    return Var(x, (A, b), bw)


class Adam:
    def __init__(self, params, lr=1e-3, b1=0.9, b2=0.999, eps=1e-8, wd=0.0):
        self.p = params
        self.lr, self.b1, self.b2, self.eps, self.wd = lr, b1, b2, eps, wd
        self.m = [np.zeros_like(p.v) for p in params]
        self.s = [np.zeros_like(p.v) for p in params]
        self.t = 0

    def step(self, lr=None, clip=None):
        lr = self.lr if lr is None else lr
        self.t += 1
        grads = [np.zeros_like(p.v) if p.g is None else p.g for p in self.p]
        if clip is not None:
            gn = np.sqrt(sum((g ** 2).sum() for g in grads))
            if gn > clip:
                grads = [g * (clip / gn) for g in grads]
        for k, (p, g) in enumerate(zip(self.p, grads)):
            self.m[k] = self.b1 * self.m[k] + (1 - self.b1) * g
            self.s[k] = self.b2 * self.s[k] + (1 - self.b2) * g * g
            mh = self.m[k] / (1 - self.b1 ** self.t)
            sh = self.s[k] / (1 - self.b2 ** self.t)
            p.v -= lr * (mh / (np.sqrt(sh) + self.eps) + self.wd * p.v)
            p.g = None
