"""Neural prosody model: learns how a sentence of sounds is SUNG/SPOKEN, tone relative to the speaker's own Sa.

Input: the sequence of learned sound units of a stretch of speech (a whole sentence of context, not one unit at a time).
Output per unit (64 ms): pitch in semitones from the speaker's median pitch (Sa), voiced probability and loudness.
It never sees a speaker id or a voice: it can only learn tonic-relative melody, which the reference voice then performs at
its own register (V6 rule). A stack of dilated convolutions gives it about two seconds of sentence context."""
import json
import os
import numpy as np

from . import nn

CTX_LAYERS = ((5, 1), (5, 2), (5, 4), (5, 8))
STYLE_DIM = 6


def style_vector(ids, st, vo, en):
    """How this speaker/recording moves (not what it says): pitch range and wobble, loudness range and wobble, voiced share,
    sound-change rate (a speaking-rate proxy). Measured on a style reference window; the content of that window is irrelevant."""
    ids, st, vo, en = (np.asarray(x) for x in (ids, st, vo, en))
    v = vo > 0.5
    if v.sum() < 5:
        return np.zeros(STYLE_DIM)
    s = st[v]
    pair = v[1:] & v[:-1]
    return np.array([s.std(), np.abs(np.diff(st))[pair].mean() if pair.any() else 0.0, vo.mean(), en.std(), np.abs(np.diff(en)).mean(),
                     float(np.mean(ids[1:] != ids[:-1]))])


class ProsodyNet:
    def __init__(self, units, dim=32, hidden=64, seed=7, style_dim=0):
        self.units, self.dim, self.hidden, self.style_dim = int(units), int(dim), int(hidden), int(style_dim)
        self.style_mu, self.style_sd = np.zeros(self.style_dim), np.ones(self.style_dim)
        r = np.random.default_rng(seed)
        self.p = {"E": nn.param(r.normal(0, 0.3, (self.units, self.dim)))}
        cin = self.dim + self.style_dim
        for i, (k, d) in enumerate(CTX_LAYERS):
            lim = np.sqrt(6.0 / (k * cin + hidden))
            self.p[f"c{i}.W"] = nn.param(r.uniform(-lim, lim, (k, cin, hidden)))
            self.p[f"c{i}.b"] = nn.param(np.zeros(hidden))
            cin = hidden
        for h in ("st", "vo", "en"):
            lim = np.sqrt(6.0 / (hidden + 1))
            self.p[f"{h}.W"] = nn.param(r.uniform(-lim, lim, (hidden, 1)))
            self.p[f"{h}.b"] = nn.param(np.zeros(1))

    def _style(self, style, B, T):
        s = (np.asarray(style, np.float64).reshape(B, -1) - self.style_mu) / self.style_sd
        return np.repeat(s[:, None, :], T, axis=1)

    def _forward(self, ids, style=None):
        x = nn.embedding(ids, self.p["E"])
        if self.style_dim:
            x = nn.concat_const(x, self._style(style, ids.shape[0], ids.shape[1]))
        for i, (k, d) in enumerate(CTX_LAYERS):
            y = nn.relu(nn.conv1d(x, self.p[f"c{i}.W"], self.p[f"c{i}.b"], dilation=d))
            x = nn.add(x, y) if i > 0 else y
        return {h: nn.linear(x, self.p[f"{h}.W"], self.p[f"{h}.b"]) for h in ("st", "vo", "en")}

    def fit(self, ids, st, vo, en, style=None, steps=1500, batch=32, lr=2e-3, seed=3, log=print):
        """ids (N,n) unit ids; st semitones from the speaker's Sa; vo voiced fraction; en loudness (all per unit)."""
        r = np.random.default_rng(seed)
        if self.style_dim:
            style = np.asarray(style, np.float64)
            self.style_mu, self.style_sd = style.mean(0), style.std(0) + 1e-6
        opt = nn.Adam(self.p)
        history = []
        for step in range(steps):
            b = r.integers(0, len(ids), size=min(batch, len(ids)))
            out = self._forward(ids[b], style[b] if self.style_dim else None)
            voiced = (vo[b] > 0.5).astype(np.float64)
            m_st = voiced[..., None]
            loss = nn.masked_l1(out["st"], st[b][..., None], m_st)
            loss = nn.scalar_add(loss, nn.bce_with_logits(out["vo"], (vo[b][..., None] > 0.5).astype(np.float64)), 0.5)
            loss = nn.scalar_add(loss, nn.masked_l1(out["en"], en[b][..., None], np.ones_like(m_st)), 0.25)
            opt.zero_grad(); loss.backward(); opt.step(lr * min(1.0, (step + 1) / 50) * (0.3 + 0.7 * (1 - step / steps)))
            history.append(float(loss.data))
            if (step + 1) % 500 == 0:
                log(f"prosody net step {step + 1}/{steps}  loss {np.mean(history[-200:]):.3f}")
        return {"steps": steps, "final_loss": float(np.mean(history[-200:]))}

    def predict(self, ids, style=None):
        ids = np.asarray(ids, np.int64)
        single = ids.ndim == 1
        with nn.no_grad():
            if single and style is not None:
                style = np.asarray(style, np.float64)[None]
            out = self._forward(ids[None] if single else ids, style)
        st, vo, en = (out[h].data[..., 0] for h in ("st", "vo", "en"))
        vo = 1.0 / (1.0 + np.exp(-vo))
        return (st[0], vo[0], en[0]) if single else (st, vo, en)

    def evaluate(self, ids, st, vo, en, style=None):
        """Correlation of predicted vs real melody on voiced units, plus mean absolute error in semitones."""
        pst, pvo, pen = self.predict(ids, style)
        m = vo > 0.5
        if m.sum() < 20:
            return {"units": int(m.sum()), "melody_correlation": None}
        c = float(np.corrcoef(pst[m], st[m])[0, 1]) if pst[m].std() > 0 and st[m].std() > 0 else 0.0
        cen = float(np.corrcoef(pen.ravel(), en.ravel())[0, 1]) if pen.std() > 0 and en.std() > 0 else 0.0
        return {"units": int(m.sum()), "melody_correlation": c, "melody_abs_error_semitones": float(np.abs(pst[m] - st[m]).mean()),
                "loudness_correlation": cen, "voiced_accuracy": float(np.mean((pvo > 0.5) == (vo > 0.5)))}

    def save(self, path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        np.savez(path, units=self.units, dim=self.dim, hidden=self.hidden, style_dim=self.style_dim, style_mu=self.style_mu, style_sd=self.style_sd,
                 **{k: v.data for k, v in self.p.items()})

    @classmethod
    def load(cls, path):
        z = np.load(path)
        sd = int(z["style_dim"]) if "style_dim" in z.files else 0
        net = cls(int(z["units"]), int(z["dim"]), int(z["hidden"]), style_dim=sd)
        if sd:
            net.style_mu, net.style_sd = z["style_mu"], z["style_sd"]
        for k in net.p:
            net.p[k] = nn.param(z[k])
        return net


def file_inactive(D, fi, cache):
    """Frames of a recording that are silence/pause (from the same activity measure used for window selection)."""
    key = ("act", fi)
    if key not in cache:
        from .stage1 import activity
        cache[key] = ~np.asarray(activity(D.mels[fi])[0], bool)
    return cache[key]


def window_targets(model, D, mean, std, fi, a, tonic, f0, voicing, frames=250, n_units=60, inactive=None):
    """(ids, semitones from Sa, voiced share, loudness, silent-unit flag) per 64 ms unit of one window, or None."""
    step = int(model.cfg["stride"] * model.cfg.get("unit_stride", 1))
    if tonic <= 0 or a + frames > len(D.mels[fi]):
        return None
    x = D.get(fi, a, mean, std, frames)
    ids = model.units(x[None])[::step]
    n = min(len(ids), n_units)
    if n < n_units:
        return None
    st_u, vo_u, en_u, sil_u = np.zeros(n), np.zeros(n), np.zeros(n), np.zeros(n, bool)
    lvl = D.mels[fi].mean(1) - D.offs[fi]
    for j in range(n):
        lo, hi = a + j * step, a + (j + 1) * step
        seg = f0[lo:hi]
        vo_u[j] = float(np.mean(voicing[lo:hi] > 0.5))
        if (seg > 0).any():
            st_u[j] = float(np.clip(12 * np.log2(np.median(seg[seg > 0]) / tonic), -12, 12))
        en_u[j] = float(lvl[lo:hi].mean())
        if inactive is not None:
            sil_u[j] = float(np.mean(inactive[lo:hi])) >= 0.75
    return ids[:n], st_u, vo_u, en_u, sil_u


def file_prosody(D, fi, tonics, cache):
    from . import vocoder, preprocess
    if fi not in cache:
        y = preprocess.load_any(D.files[fi][1])
        f0, voicing = vocoder.frame_prosody(y, len(D.mels[fi]))
        tonic = tonics.get(D.files[fi][0]) or (float(np.median(f0[f0 > 0])) if (f0 > 0).any() else 0.0)
        cache[fi] = (f0, voicing, tonic)
    return cache[fi]


def collect(model, D, mean, std, tonics, group="train", max_windows=3000, seed=11, n_units=60, frames=250):
    """Training material: unit ids of real windows with tonic-relative pitch, voicing, loudness and silent units measured on the
    audio, plus the style vector of ANOTHER window of the same speaker (the style reference). Returns a dict of arrays or None."""
    rng = np.random.default_rng(seed)
    W = D.win[group]
    if len(W) == 0:
        return None
    pick = rng.permutation(len(W))[:max_windows]
    cache, rows = {}, []
    for k in pick:
        fi, a = int(W[k][0]), int(W[k][1])
        f0, voicing, tonic = file_prosody(D, fi, tonics, cache)
        t = window_targets(model, D, mean, std, fi, a, tonic, f0, voicing, frames, n_units, file_inactive(D, fi, cache))
        if t is not None:
            rows.append((D.files[fi][0], t))
    if not rows:
        return None
    by = {}
    for i, (spk, _) in enumerate(rows):
        by.setdefault(spk, []).append(i)
    style = np.zeros((len(rows), STYLE_DIM))
    for i, (spk, _) in enumerate(rows):
        others = [j for j in by[spk] if j != i] or by[spk]
        style[i] = style_vector(*rows[int(rng.choice(others))][1][:4])
    g = lambda k: np.array([r[1][k] for r in rows])
    return {"ids": g(0), "st": g(1), "vo": g(2), "en": g(3), "silent": g(4), "style": style}
