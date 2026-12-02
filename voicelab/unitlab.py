"""Audio-only learning of discrete sound units (no text, no labels).

A convolutional auto-encoder whose bottleneck is a codebook (VQ-VAE): every 16 ms frame must be described
by ONE of K codes, so the codes become phone-like sound units (silence, fricatives, vowels, ...).  Later,
text/phoneme labels are attached to the units instead of being learned from scratch.
"""
import json, os
import numpy as np
from . import nn
from .nn import param


class UnitAE:
    def __init__(self, n_mels=64, d=96, dz=32, K=96, seed=0, stride=1):
        if n_mels not in (64, 128, 256):
            raise ValueError("n_mels must be one of 64, 128, or 256")
        self.cfg = dict(n_mels=n_mels, d=d, dz=dz, K=K, stride=stride)
        rng = np.random.default_rng(seed)
        self.p = {}
        def conv(n, k, i, o):
            lim = np.sqrt(6.0 / (k * i + o)); self.p[n + ".W"] = param(rng.uniform(-lim, lim, (k, i, o))); self.p[n + ".b"] = param(np.zeros(o))
        def lin(n, i, o):
            lim = np.sqrt(6.0 / (i + o)); self.p[n + ".W"] = param(rng.uniform(-lim, lim, (i, o))); self.p[n + ".b"] = param(np.zeros(o))
        def ln(n, dim): self.p[n + ".g"] = param(np.ones(dim)); self.p[n + ".be"] = param(np.zeros(dim))
        conv("e1", 5, n_mels, d); ln("l2", d); conv("e2", 5, d, d); ln("l3", d); conv("e3", 5, d, d); lin("eo", d, dz)
        self.p["E"] = param(rng.normal(0, 0.5, (K, dz)))
        conv("d1", 5, dz, d); ln("l5", d); conv("d2", 5, d, d); lin("do", d, n_mels)
        self.ready = False                      # codebook initialised from data on first batch

    def _ln(self, x, n): return nn.layernorm(x, self.p[n + ".g"], self.p[n + ".be"])
    def _conv(self, x, n): return nn.conv1d(x, self.p[n + ".W"], self.p[n + ".b"])

    def encode(self, mel):
        h = nn.relu(self._conv(nn.Tensor(mel), "e1"))
        h = nn.relu(self._conv(self._ln(h, "l2"), "e2"))
        h = nn.relu(self._conv(self._ln(h, "l3"), "e3"))
        z = nn.linear(h, self.p["eo.W"], self.p["eo.b"])
        r = self.cfg["stride"]
        return nn.pool_time(z, r) if r > 1 else z          # one code per r frames (r*16 ms)

    def decode(self, q):
        r = self.cfg["stride"]
        if r > 1:
            q = nn.repeat_time(q, r)
        h = nn.relu(self._conv(q, "d1"))
        h = nn.relu(self._conv(self._ln(h, "l5"), "d2"))
        return nn.linear(h, self.p["do.W"], self.p["do.b"])

    def loss(self, mel, beta=0.25, use_vq=True):
        z = self.encode(mel)
        if use_vq and not self.ready:                              # k-means-style init: codes = random encoder outputs
            flat = z.data.reshape(-1, z.data.shape[-1]); rs = np.random.default_rng(1)
            self.p["E"].data = flat[rs.choice(len(flat), self.cfg["K"], replace=False)].copy(); self.ready = True
        if use_vq:
            q, lv, idx = nn.vq(z, self.p["E"], beta)
        else:
            q, lv, idx = z, None, None
        out = self.decode(q)
        mel = mel[:, :out.data.shape[1]]
        l1 = nn.masked_l1(out, mel, np.ones(mel.shape[:2] + (1,)))
        total = l1 if lv is None else nn.scalar_add(l1, lv, 1.0)
        return total, float(l1.data), idx

    def units(self, mel):
        """mel (1,T,n_mels) -> unit index per frame (each unit is repeated over its `stride` frames)."""
        with nn.no_grad():
            z = self.encode(mel).data[0]
            E = self.p["E"].data
            idx = ((z ** 2).sum(1, keepdims=True) - 2 * z @ E.T + (E ** 2).sum(1)[None]).argmin(1)
        out = np.repeat(idx, self.cfg["stride"])
        return np.pad(out, (0, mel.shape[1] - len(out)), mode="edge") if len(out) < mel.shape[1] else out

    def decode_units(self, idx):
        """idx = per-frame units as returned by units() -> mel frames."""
        r = self.cfg["stride"]
        with nn.no_grad():
            q = nn.Tensor(self.p["E"].data[idx[::r]][None])
            return self.decode(q).data[0]

    def revive_dead(self, idx_count, z_flat, rng):
        dead = np.where(idx_count == 0)[0]
        for k in dead:
            self.p["E"].data[k] = z_flat[rng.integers(len(z_flat))] + 0.01 * rng.normal(size=z_flat.shape[1])
        return len(dead)

    def save(self, path, opt, step, extra=None):
        arrs = {"p/" + k: v.data for k, v in self.p.items()}
        arrs.update({"m/" + k: v for k, v in opt.m.items()}); arrs.update({"v/" + k: v for k, v in opt.v.items()})
        arrs["meta"] = np.frombuffer(json.dumps(dict(step=step, adam_t=opt.t, cfg=self.cfg, ready=self.ready, **(extra or {}))).encode(), np.uint8)
        np.savez(path + ".tmp.npz", **arrs); os.replace(path + ".tmp.npz", path)

    def load(self, path, opt):
        z = np.load(path); meta = json.loads(bytes(z["meta"]).decode())
        for k in self.p:
            self.p[k].data = z["p/" + k].astype(nn.DT); opt.m[k], opt.v[k] = z["m/" + k], z["v/" + k]
        opt.t = meta["adam_t"]; self.ready = meta["ready"]
        return meta
