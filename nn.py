"""Minimal reverse-mode autograd + layers + Adam, NumPy only (CPU).

Everything the model needs is a primitive op with a hand-written backward,
so the whole stack is verifiable with finite-difference gradient checks.
"""
import numpy as np

DT = np.float32          # tests switch this to float64 for gradient checks
_GRAD = True


class no_grad:
    def __enter__(self):
        global _GRAD
        self.prev, _GRAD = _GRAD, False
    def __exit__(self, *a):
        global _GRAD
        _GRAD = self.prev


class Tensor:
    __slots__ = ("data", "grad", "_prev", "_back", "requires_grad")

    def __init__(self, data, prev=(), requires_grad=False):
        self.data = np.asarray(data, dtype=DT)
        self.grad = None
        self._prev = prev if _GRAD else ()
        self._back = None
        self.requires_grad = _GRAD and (requires_grad or any(p.requires_grad for p in prev))

    def _acc(self, g):
        if not self.requires_grad:
            return
        if self.grad is None:
            self.grad = np.zeros_like(self.data)
        self.grad += g

    def backward(self):
        topo, seen = [], set()

        def build(v):
            if id(v) in seen:
                return
            seen.add(id(v))
            for p in v._prev:
                build(p)
            topo.append(v)

        build(self)
        self.grad = np.ones_like(self.data)
        for v in reversed(topo):
            if v._back is not None and v.grad is not None:
                v._back(v.grad)


def param(arr):
    return Tensor(arr, requires_grad=True)


def _finish(out, back):
    if out.requires_grad:
        out._back = back
    return out


def add(a, b):
    out = Tensor(a.data + b.data, (a, b))
    return _finish(out, lambda g: (a._acc(g), b._acc(g)))


def mul_const(x, m):
    out = Tensor(x.data * m, (x,))
    return _finish(out, lambda g: x._acc(g * m))


def relu(x):
    out = Tensor(np.maximum(x.data, 0), (x,))
    return _finish(out, lambda g: x._acc(g * (x.data > 0)))


def tanh(x):
    t = np.tanh(x.data)
    out = Tensor(t, (x,))
    return _finish(out, lambda g: x._acc(g * (1 - t * t)))


def add_seq_vec(x, v):
    """x (B,T,C) + v (B,C) broadcast over time."""
    out = Tensor(x.data + v.data[:, None, :], (x, v))
    return _finish(out, lambda g: (x._acc(g), v._acc(g.sum(1))))


def masked_mean_time(x, mask):
    """x (B,M,C), mask (B,M,1) -> (B,C): mean over valid frames (global pooling, no temporal detail)."""
    den = np.maximum(mask.sum(1), 1.0)
    out = Tensor((x.data * mask).sum(1) / den, (x,))
    return _finish(out, lambda g: x._acc(g[:, None, :] * mask / den[:, None, :]))


def concat_const(a, c):
    """concat([a, c], -1) where c is a constant (no gradient)."""
    out = Tensor(np.concatenate([a.data, np.asarray(c, a.data.dtype)], -1), (a,))
    k = a.data.shape[-1]
    return _finish(out, lambda g: a._acc(g[..., :k]))


def pool_time(x, r):
    """(B,T,D) -> (B,T//r,D): average each group of r frames (temporal down-sampling)."""
    B, T, D = x.data.shape
    out = Tensor(x.data[:, :T // r * r].reshape(B, T // r, r, D).mean(2), (x,))
    def back(g):
        gx = np.zeros_like(x.data)
        gx[:, :T // r * r] = np.repeat(g / r, r, axis=1)
        x._acc(gx)
    return _finish(out, back)


def repeat_time(x, r):
    """(B,T,D) -> (B,T*r,D): repeat every frame r times (up-sampling)."""
    B, T, D = x.data.shape
    out = Tensor(np.repeat(x.data, r, axis=1), (x,))
    return _finish(out, lambda g: x._acc(g.reshape(B, T, r, D).sum(2)))


def vq(x, E, beta=0.25):
    """Vector quantiser with straight-through gradient (VQ-VAE).
    x (B,T,D) -> (q, loss, idx): q has the codebook vectors as value and passes gradients straight to x;
    loss = codebook term (moves E towards x) + beta * commitment term (moves x towards E)."""
    xd, Ed = x.data, E.data
    flat = xd.reshape(-1, xd.shape[-1])
    d = (flat ** 2).sum(1, keepdims=True) - 2 * flat @ Ed.T + (Ed ** 2).sum(1)[None, :]
    idx = d.argmin(1)
    qf = Ed[idx]
    q = Tensor(qf.reshape(xd.shape), (x,))
    if q.requires_grad:
        q._back = lambda g: x._acc(g)
    diff = flat - qf
    nel = flat.size
    loss = Tensor(np.array((diff ** 2).mean() * (1 + beta)), (x, E))

    def back(g):
        gE = np.zeros_like(Ed)
        np.add.at(gE, idx, -2 * diff / nel * g)
        E._acc(gE)
        x._acc((2 * beta * diff / nel * g).reshape(xd.shape))
    _finish(loss, back)
    return q, loss, idx.reshape(xd.shape[:-1])


def squeeze_last(x):
    out = Tensor(x.data[..., 0], (x,))
    return _finish(out, lambda g: x._acc(g[..., None]))


def linear(x, W, b):
    out = Tensor(x.data @ W.data + b.data, (x, W, b))

    def back(g):
        x._acc(g @ W.data.T)
        W._acc(x.data.reshape(-1, x.data.shape[-1]).T @ g.reshape(-1, g.shape[-1]))
        b._acc(g.reshape(-1, g.shape[-1]).sum(0))
    return _finish(out, back)


def conv1d(x, W, b, dilation=1):
    """Dilated same-padded 1-D convolution for (B,T,C) inputs."""
    B, T, C = x.data.shape
    K, _, D = W.data.shape
    if K % 2 != 1 or dilation < 1:
        raise ValueError("K must be odd and dilation positive")
    pad = (K // 2) * dilation
    xp = np.pad(x.data, ((0, 0), (pad, pad), (0, 0)))
    U = np.concatenate([xp[:, k*dilation:k*dilation + T, :] for k in range(K)], axis=2)
    Wf = W.data.reshape(K*C, D)
    out = Tensor(U @ Wf + b.data, (x, W, b))
    def back(g):
        W._acc((U.reshape(-1, K*C).T @ g.reshape(-1, D)).reshape(K,C,D))
        b._acc(g.reshape(-1,D).sum(0))
        gU = g @ Wf.T
        gxp = np.zeros_like(xp)
        for k in range(K):
            gxp[:, k*dilation:k*dilation+T, :] += gU[:,:,k*C:(k+1)*C]
        x._acc(gxp[:,pad:pad+T,:])
    return _finish(out, back)


def sigmoid(x):
    y = 1.0 / (1.0 + np.exp(-np.clip(x.data, -40, 40)))
    out = Tensor(y, (x,))
    return _finish(out, lambda g: x._acc(g * y * (1-y)))


def bce_with_logits(logits, target, weight=1.0):
    """Mean-normalised weighted binary cross entropy."""
    z = logits.data
    t = np.broadcast_to(np.asarray(target, dtype=z.dtype), z.shape)
    w = np.broadcast_to(np.asarray(weight, dtype=z.dtype), z.shape)
    loss = np.maximum(z, 0) - z*t + np.log1p(np.exp(-np.abs(z)))
    den = max(float(w.sum()), 1e-12)
    out = Tensor(np.array((loss*w).sum()/den), (logits,))
    prob = 1/(1+np.exp(-np.clip(z,-40,40)))
    return _finish(out, lambda g: logits._acc(g*w*(prob-t)/den))

def layernorm(x, gamma, beta, eps=1e-5):
    mu = x.data.mean(-1, keepdims=True)
    var = x.data.var(-1, keepdims=True)
    inv = 1.0 / np.sqrt(var + eps)
    xh = (x.data - mu) * inv
    out = Tensor(xh * gamma.data + beta.data, (x, gamma, beta))

    def back(g):
        gamma._acc((g * xh).reshape(-1, xh.shape[-1]).sum(0))
        beta._acc(g.reshape(-1, g.shape[-1]).sum(0))
        dxh = g * gamma.data
        x._acc(inv * (dxh - dxh.mean(-1, keepdims=True) - xh * (dxh * xh).mean(-1, keepdims=True)))
    return _finish(out, back)


def embedding(idx, E):
    out = Tensor(E.data[idx], (E,))

    def back(g):
        if E.grad is None:
            E.grad = np.zeros_like(E.data)
        np.add.at(E.grad, idx, g)
    return _finish(out, back)


def gather_rows(x, idx):
    """x (B,T,C), idx (B,M) -> (B,M,C)  (the length regulator's expansion)."""
    bi = np.arange(x.data.shape[0])[:, None]
    out = Tensor(x.data[bi, idx], (x,))

    def back(g):
        gx = np.zeros_like(x.data)
        np.add.at(gx, (bi, idx), g)
        x._acc(gx)
    return _finish(out, back)


def masked_l1(pred, target, mask):
    """pred,target (B,M,C); mask (B,M,1)."""
    diff = pred.data - target
    denom = max(float(mask.sum()) * pred.data.shape[-1], 1.0)
    out = Tensor(np.array((np.abs(diff) * mask).sum() / denom), (pred,))
    return _finish(out, lambda g: pred._acc(g * np.sign(diff) * mask / denom))


def masked_mse(pred, target, mask):
    diff = pred.data - target
    denom = max(float(mask.sum()), 1.0)
    out = Tensor(np.array((diff ** 2 * mask).sum() / denom), (pred,))
    return _finish(out, lambda g: pred._acc(g * 2 * diff * mask / denom))


def scalar_add(a, b, wb=1.0):
    out = Tensor(a.data + wb * b.data, (a, b))
    return _finish(out, lambda g: (a._acc(g), b._acc(g * wb)))


class Adam:
    def __init__(self, params, b1=0.9, b2=0.999, eps=1e-8):
        self.params = params                     # dict name -> Tensor
        self.b1, self.b2, self.eps = b1, b2, eps
        self.m = {k: np.zeros_like(p.data) for k, p in params.items()}
        self.v = {k: np.zeros_like(p.data) for k, p in params.items()}
        self.t = 0

    def zero_grad(self):
        for p in self.params.values():
            p.grad = None

    def step(self, lr, clip=1.0):
        gn = float(np.sqrt(sum(float((p.grad ** 2).sum()) for p in self.params.values() if p.grad is not None)))
        scale = min(1.0, clip / (gn + 1e-12))
        self.t += 1
        c1, c2 = 1 - self.b1 ** self.t, 1 - self.b2 ** self.t
        for k, p in self.params.items():
            if p.grad is None:
                continue
            g = p.grad * scale
            self.m[k] = self.b1 * self.m[k] + (1 - self.b1) * g
            self.v[k] = self.b2 * self.v[k] + (1 - self.b2) * g * g
            p.data -= (lr * (self.m[k] / c1) / (np.sqrt(self.v[k] / c2) + self.eps)).astype(p.data.dtype)
        self.zero_grad()
        return gn
