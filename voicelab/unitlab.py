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
    def __init__(self, n_mels=64, d=96, dz=32, K=96, seed=0, stride=1, levels=1, smooth=0.0, unit_stride=1):
        self.cfg = dict(n_mels=n_mels, d=d, dz=dz, K=K, stride=stride)
        if unit_stride > 1:
            self.cfg["unit_stride"] = unit_stride
        if levels > 1:
            self.cfg["levels"] = levels
        if smooth:
            self.cfg["smooth"] = smooth
        rng = np.random.default_rng(seed)
        self.p = {}
        def conv(n, k, i, o):
            lim = np.sqrt(6.0 / (k * i + o)); self.p[n + ".W"] = param(rng.uniform(-lim, lim, (k, i, o))); self.p[n + ".b"] = param(np.zeros(o))
        def lin(n, i, o):
            lim = np.sqrt(6.0 / (i + o)); self.p[n + ".W"] = param(rng.uniform(-lim, lim, (i, o))); self.p[n + ".b"] = param(np.zeros(o))
        def ln(n, dim): self.p[n + ".g"] = param(np.ones(dim)); self.p[n + ".be"] = param(np.zeros(dim))
        conv("e1", 5, n_mels, d); ln("l2", d); conv("e2", 5, d, d); ln("l3", d); conv("e3", 5, d, d); lin("eo", d, dz)
        self.p["E"] = param(rng.normal(0, 0.5, (K, dz)))
        for lv in range(2, levels + 1):
            self.p[f"E{lv}"] = param(rng.normal(0, 0.2, (K, dz)))      # residual codebooks: detail on top of the unit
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

    def _book(self, lv):
        return self.p["E" if lv == 0 else f"E{lv + 1}"]

    def quantize_np(self, z):
        """z (B,T,dz) -> ([unit index per level], summed codebook vectors): level 0 = the unit, further levels = residual detail.
        With unit_stride u > 1 the unit lasts u frames (u*16 ms, phone-like); the residual levels still work at frame rate."""
        B, T, d = z.shape; u = self.cfg.get("unit_stride", 1); idxs = []
        if u > 1:
            pad = (-T) % u; zp = np.concatenate([z, np.repeat(z[:, -1:], pad, 1)], 1) if pad else z
            z0 = zp.reshape(B, -1, u, d).mean(2).reshape(-1, d); E = self.p["E"].data
            i0 = ((z0 ** 2).sum(1, keepdims=True) - 2 * z0 @ E.T + (E ** 2).sum(1)[None]).argmin(1)
            idxs.append(i0.reshape(B, -1)); q = np.repeat(E[i0].reshape(B, -1, d), u, axis=1)[:, :T].reshape(-1, d); first = 1
        else:
            q = np.zeros((B * T, d), z.dtype); first = 0
        flat = z.reshape(-1, d)
        for lv in range(first, self.cfg.get("levels", 1)):
            E = self._book(lv).data; r = flat - q
            i = ((r ** 2).sum(1, keepdims=True) - 2 * r @ E.T + (E ** 2).sum(1)[None]).argmin(1); idxs.append(i.reshape(B, T)); q = q + E[i]
        return idxs, q.reshape(B, T, d)

    def loss(self, mel, beta=0.25, use_vq=True, speaker_ids=None, speaker_weight=0.0, target=None):
        z = self.encode(mel)
        L = self.cfg.get("levels", 1)
        if use_vq and not self.ready:                              # k-means-style init: codes = random encoder outputs
            flat = z.data.reshape(-1, z.data.shape[-1]); rs = np.random.default_rng(1); rem = flat
            u = self.cfg.get("unit_stride", 1)
            if u > 1:
                B_, T_, d_ = z.data.shape; z0 = z.data[:, :T_ // u * u].reshape(B_, -1, u, d_).mean(2).reshape(-1, d_)
                self.p["E"].data = z0[rs.choice(len(z0), self.cfg["K"], replace=len(z0) < self.cfg["K"])].copy().astype(self.p["E"].data.dtype)
                i0 = ((z0 ** 2).sum(1, keepdims=True) - 2 * z0 @ self.p["E"].data.T + (self.p["E"].data ** 2).sum(1)[None]).argmin(1)
                rem = flat - np.repeat(self.p["E"].data[i0].reshape(B_, -1, d_), u, axis=1).reshape(-1, d_)
            for lv in range(1 if u > 1 else 0, L):
                book = self._book(lv); book.data = rem[rs.choice(len(rem), self.cfg["K"], replace=len(rem) < self.cfg["K"])].copy().astype(book.data.dtype)
                i = ((rem ** 2).sum(1, keepdims=True) - 2 * rem @ book.data.T + (book.data ** 2).sum(1)[None]).argmin(1); rem = rem - book.data[i]
            self.ready = True
        if use_vq:
            u = self.cfg.get("unit_stride", 1)
            if u > 1:
                assert z.data.shape[1] % u == 0, "window length must be a multiple of unit_stride"
                q0, lv, idx = nn.vq(nn.pool_time(z, u), self.p["E"], beta); q = nn.repeat_time(q0, u)
            else:
                q, lv, idx = nn.vq(z, self.p["E"], beta)
            for k in range(1, L):                                  # residual levels: codebook learns by its own term, decoder gradient goes through level 0 only
                r = nn.add(z, nn.mul_const(nn.Tensor(q.data), -1.0))
                qk, lvk, _ = nn.vq(r, self._book(k), beta)
                q = nn.add(q, nn.Tensor(qk.data)); lv = nn.scalar_add(lv, lvk, 1.0)
        else:
            q, lv, idx = z, None, None
        out = self.decode(q)
        mel = (mel if target is None else target)[:, :out.data.shape[1]]      # target = clean speech when the input is speech+music
        l1 = nn.masked_l1(out, mel, np.ones(mel.shape[:2] + (1,)))
        total = l1 if lv is None else nn.scalar_add(l1, lv, 1.0)
        w = self.cfg.get("smooth", 0.0)
        if w and z.data.shape[1] > 1:                              # stable units: neighbouring frames should not jump
            d = z.data[:, 1:] - z.data[:, :-1]; sm = nn.Tensor(np.array(w * (d ** 2).mean()), (z,))
            def back(g, z=z, d=d, w=w):
                c = 2 * w * d / d.size * g; gz = np.zeros_like(z.data); gz[:, 1:] += c; gz[:, :-1] -= c; z._acc(gz)
            nn._finish(sm, back); total = nn.scalar_add(total, sm, 1.0)
        # Batch-level speaker adversary: remove stable speaker offsets from the
        # continuous latent while retaining frame-varying phonetic/style information.
        if speaker_ids is not None and speaker_weight > 0:
            sid = np.asarray(speaker_ids).reshape(-1)
            if len(sid) == z.data.shape[0] and len(np.unique(sid)) > 1:
                groups = np.unique(sid); means = {g: z.data[sid == g].mean((0, 1)) for g in groups}
                counts = {g: int((sid == g).sum()) * z.data.shape[1] for g in groups}
                total_frames = float(sum(counts.values()))
                global_mean = sum(means[g] * counts[g] for g in groups) / total_frames
                penalty = sum((counts[g] / total_frames) * np.mean((means[g] - global_mean) ** 2) for g in groups)
                inv = nn.Tensor(np.array(float(speaker_weight) * penalty), (z,))
                def inv_back(g, z=z, sid=sid, means=means, global_mean=global_mean,
                             total_frames=total_frames, weight=float(speaker_weight), groups=groups):
                    gz = np.zeros_like(z.data)
                    scale = 2.0 * weight * g / (total_frames * z.data.shape[-1])
                    for group in groups:
                        mask = sid == group
                        gz[mask] = scale * (means[group] - global_mean)
                    z._acc(gz)
                nn._finish(inv, inv_back); total = nn.scalar_add(total, inv, 1.0)
        return total, float(l1.data), idx

    def units(self, mel):
        """mel (1,T,n_mels) -> unit index per frame (each unit is repeated over its `stride` frames)."""
        if self.cfg.get("unit_stride", 1) > 1:
            with nn.no_grad():
                idxs, _ = self.quantize_np(self.encode(mel).data)
            out = np.repeat(idxs[0][0], self.cfg["unit_stride"])
            return np.pad(out, (0, max(0, mel.shape[1] - len(out))), mode="edge")[:mel.shape[1]]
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
