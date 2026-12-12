"""Pause model: where a speaker breaks and for how long, learned from audio as a sentence-level sequence.

Input: the speech units of a stretch in order WITHOUT the silences, plus a style reference (speaking-rate / wobble statistics of
another window of the same speaker). Output per unit: probability of a pause right after it and the pause length. It sees no
speaker id. The reading stage needs exactly this: text gives the words, this says where the speaker breathes."""
import numpy as np

from . import nn
from .prosody_net import CTX_LAYERS, STYLE_DIM


def pause_data(d, n=30, step_s=0.064):
    """From prosody_net.collect(): sequences of n speech units with a break flag and log pause seconds after each."""
    ids_l, br_l, du_l, va_l, st_l = [], [], [], [], []
    for i in range(len(d["ids"])):
        sil = d["silent"][i]
        keep = np.flatnonzero(~sil)
        if len(keep) < n + 1:
            continue
        keep = keep[:n + 1]
        br, du, va = np.zeros(n), np.zeros(n), np.ones(n)
        for j in range(n):
            gap = int(keep[j + 1] - keep[j] - 1)
            if gap >= 1:
                br[j] = 1.0
                du[j] = np.log(gap * step_s)
        ids_l.append(d["ids"][i][keep[:n]]); br_l.append(br); du_l.append(du); va_l.append(va); st_l.append(d["style"][i])
    if not ids_l:
        return None
    return {"ids": np.array(ids_l), "brk": np.array(br_l), "dur": np.array(du_l), "valid": np.array(va_l), "style": np.array(st_l)}


class PauseNet:
    def __init__(self, units, dim=32, hidden=64, seed=5, style_dim=STYLE_DIM):
        self.units, self.dim, self.hidden, self.style_dim = int(units), int(dim), int(hidden), int(style_dim)
        self.style_mu, self.style_sd = np.zeros(self.style_dim), np.ones(self.style_dim)
        self.threshold = 0.5
        r = np.random.default_rng(seed)
        self.p = {"E": nn.param(r.normal(0, 0.3, (self.units, self.dim)))}
        cin = self.dim + self.style_dim
        for i, (k, d) in enumerate(CTX_LAYERS):
            lim = np.sqrt(6.0 / (k * cin + hidden))
            self.p[f"c{i}.W"] = nn.param(r.uniform(-lim, lim, (k, cin, hidden)))
            self.p[f"c{i}.b"] = nn.param(np.zeros(hidden))
            cin = hidden
        for h in ("br", "du"):
            lim = np.sqrt(6.0 / (hidden + 1))
            self.p[f"{h}.W"] = nn.param(r.uniform(-lim, lim, (hidden, 1)))
            self.p[f"{h}.b"] = nn.param(np.zeros(1))

    def _forward(self, ids, style):
        x = nn.embedding(ids, self.p["E"])
        s = (np.asarray(style, np.float64).reshape(ids.shape[0], -1) - self.style_mu) / self.style_sd
        x = nn.concat_const(x, np.repeat(s[:, None, :], ids.shape[1], axis=1))
        for i, (k, d) in enumerate(CTX_LAYERS):
            y = nn.relu(nn.conv1d(x, self.p[f"c{i}.W"], self.p[f"c{i}.b"], dilation=d))
            x = nn.add(x, y) if i > 0 else y
        return {h: nn.linear(x, self.p[f"{h}.W"], self.p[f"{h}.b"]) for h in ("br", "du")}

    def fit(self, data, steps=1200, batch=32, lr=2e-3, seed=4, log=print):
        ids, brk, dur, valid, style = (data[k] for k in ("ids", "brk", "dur", "valid", "style"))
        self.style_mu, self.style_sd = style.mean(0), style.std(0) + 1e-6
        r = np.random.default_rng(seed)
        opt = nn.Adam(self.p)
        rate = float(brk[valid > 0].mean())
        pos_w = float(np.clip((1 - rate) / max(rate, 1e-3), 1.0, 6.0))
        hist = []
        for step in range(steps):
            b = r.integers(0, len(ids), size=min(batch, len(ids)))
            out = self._forward(ids[b], style[b])
            w = valid[b][..., None] * (1.0 + (pos_w - 1.0) * brk[b][..., None])
            loss = nn.bce_with_logits(out["br"], brk[b][..., None], w)
            loss = nn.scalar_add(loss, nn.masked_l1(out["du"], dur[b][..., None], (brk[b] * valid[b])[..., None]), 0.5)
            opt.zero_grad(); loss.backward(); opt.step(lr * min(1.0, (step + 1) / 50) * (0.3 + 0.7 * (1 - step / steps)))
            hist.append(float(loss.data))
            if (step + 1) % 400 == 0:
                log(f"pause net step {step + 1}/{steps}  loss {np.mean(hist[-150:]):.3f}")
        p, _ = self.predict(ids[: min(len(ids), 600)], style[: min(len(ids), 600)])
        v = valid[: len(p)] > 0
        self.threshold = float(np.quantile(p[v], 1.0 - rate)) if rate > 0 else 0.5
        return {"steps": steps, "final_loss": float(np.mean(hist[-150:])), "training_break_rate": rate, "threshold": self.threshold}

    def predict(self, ids, style):
        ids = np.asarray(ids, np.int64)
        single = ids.ndim == 1
        with nn.no_grad():
            out = self._forward(ids[None] if single else ids, np.asarray(style, np.float64)[None] if single else style)
        p = 1.0 / (1.0 + np.exp(-out["br"].data[..., 0]))
        dur = np.exp(out["du"].data[..., 0])
        return (p[0], dur[0]) if single else (p, dur)

    def evaluate(self, data):
        p, dur = self.predict(data["ids"], data["style"])
        v = data["valid"] > 0
        real = data["brk"][v] > 0.5
        pred = p[v] > self.threshold
        tp = float((real & pred).sum())
        prec, rec = tp / max(pred.sum(), 1), tp / max(real.sum(), 1)
        both = (data["brk"] > 0.5) & v
        c = None
        if both.sum() > 10 and np.std(np.log(dur[both])) > 0 and np.std(data["dur"][both]) > 0:
            c = float(np.corrcoef(np.log(dur[both]), data["dur"][both])[0, 1])
        return {"units": int(v.sum()), "real_break_rate": float(real.mean()), "predicted_break_rate": float(pred.mean()),
                "precision": float(prec), "recall": float(rec), "f1": float(2 * prec * rec / max(prec + rec, 1e-9)),
                "chance_f1_at_same_rate": float(real.mean()), "pause_length_correlation": c}

    def save(self, path):
        import os
        os.makedirs(os.path.dirname(path), exist_ok=True)
        np.savez(path, units=self.units, dim=self.dim, hidden=self.hidden, style_dim=self.style_dim, style_mu=self.style_mu, style_sd=self.style_sd,
                 threshold=self.threshold, **{k: v.data for k, v in self.p.items()})

    @classmethod
    def load(cls, path):
        z = np.load(path)
        net = cls(int(z["units"]), int(z["dim"]), int(z["hidden"]), style_dim=int(z["style_dim"]))
        net.style_mu, net.style_sd, net.threshold = z["style_mu"], z["style_sd"], float(z["threshold"])
        for k in net.p:
            net.p[k] = nn.param(z[k])
        return net
