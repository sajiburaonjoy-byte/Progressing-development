"""Trainable speech separator (optional tool for people who want the voice WITHOUT music/effects/noise).

Stage-1 training keeps the situation (music, effects) as part of what the model learns; this separator is a separate,
optional tool: it estimates a time-frequency ratio mask for the speech on a 64-band mel grid and applies it to the
mixture's STFT (mixture phase). `speech = mask * mixture`, `rest = mixture - speech` (music, effects, noise = the situation).
Trained on the handler's synthetic mixtures with known stems (voice + music/noise/effects, mono / slight stereo / no side).
  python -m voicelab.handler train --target separator --minutes 60
  python -m voicelab.handler separate SRC_FILE_OR_DIR OUT_DIR
Dilated residual conv net (4 blocks, 96 ch, 5 taps) on [log mid mel (64) | log side/mid ratio (64) | has-side flag].
"""
import json, os, time, hashlib
import numpy as np
from .. import audio, nn

NB = 64
DIM = 2 * NB + 1
CH = 96
DIL = (1, 2, 4, 8)
FLOOR = 1e-5


def _fb():
    return audio.mel_bank(NB)[0]                              # (NB, bins)


def mel_mag(S):
    return np.abs(S) @ _fb().T                                # (T, NB)


def features(mid, side=None):
    """(T, DIM) float32, scale-invariant: log mel relative to the clip's 95th percentile."""
    Sm = audio.stft(np.asarray(mid, np.float64)); mm = mel_mag(Sm)
    lm = np.log(mm + FLOOR); lm = lm - np.percentile(lm, 95)
    if side is None:
        ratio = np.zeros_like(lm); flag = np.zeros((len(lm), 1))
    else:
        Ss = audio.stft(np.asarray(side, np.float64))[:len(Sm)]
        ms = mel_mag(Ss)
        if len(ms) < len(mm):
            ms = np.concatenate([ms, np.zeros((len(mm) - len(ms), NB))])
        ratio = np.clip(np.log(ms + FLOOR) - np.log(mm + FLOOR), -8, 4) / 4.0; flag = np.ones((len(lm), 1))
    return np.concatenate([np.clip(lm, -12, 2) / 4.0, ratio, flag], 1).astype(np.float32)


def mask_to_bins(mask):
    """(T, NB) mel mask -> (T, bins) by smooth interpolation through the filterbank; edge bands extend to the ends."""
    fb = _fb(); den = fb.sum(0); out = (mask @ fb) / np.maximum(den, 1e-9)
    f = np.fft.rfftfreq(audio.N_FFT, 1.0 / audio.SR)
    lo = f < audio.FMIN; hi = f > audio.FMAX
    out[:, lo] = mask[:, :1]; out[:, hi] = mask[:, -1:]
    return np.clip(out, 0.0, 1.0)


def target_mask(speech, foreign, nframes):
    """ideal ratio mask on the mel grid + the weights (loud time-frequency cells count more)."""
    s = mel_mag(audio.stft(np.asarray(speech, np.float64))); f = mel_mag(audio.stft(np.asarray(foreign, np.float64)))
    n = min(nframes, len(s), len(f)); s, f = s[:n], f[:n]
    irm = s / (s + f + 1e-8)
    return irm.astype(np.float32), np.log(s + f + FLOOR)


def weighted_l1(pred, target, w):
    diff = pred.data - target
    den = max(float(w.sum()), 1e-9)
    out = nn.Tensor(np.array((np.abs(diff) * w).sum() / den), (pred,))
    return nn._finish(out, lambda g: pred._acc(g * np.sign(diff) * w / den))


class MaskSeparator:
    def __init__(self, seed=0):
        r = np.random.default_rng(seed); self.p = {}
        def add(k, sh, scale=None):
            self.p[k] = nn.param((r.normal(size=sh) * (scale or (2 / sh[0]) ** .5)).astype(np.float32))
        add("in.W", (DIM, CH)); add("in.b", (CH,))
        for i in range(len(DIL)):
            add(f"b{i}.g", (CH,)); self.p[f"b{i}.g"].data[:] = 1
            add(f"b{i}.be", (CH,)); add(f"b{i}.W", (5, CH, CH), np.sqrt(2.0 / (5 * CH))); add(f"b{i}.b", (CH,))
        add("out.W", (CH, NB), 0.05); add("out.b", (NB,)); self.p["out.b"].data[:] = 1.0     # start by passing everything
        self.extra = {}

    def forward(self, x):
        h = nn.relu(nn.linear(x, self.p["in.W"], self.p["in.b"]))
        for i, d in enumerate(DIL):
            z = nn.layernorm(h, self.p[f"b{i}.g"], self.p[f"b{i}.be"])
            z = nn.relu(nn.conv1d(z, self.p[f"b{i}.W"], self.p[f"b{i}.b"], dilation=d))
            h = nn.add(h, z)
        return nn.sigmoid(nn.linear(h, self.p["out.W"], self.p["out.b"]))

    def mask(self, mid, side=None, chunk=2048, overlap=128):
        X = features(mid, side); out = []
        if len(X) == 0:
            return np.zeros((0, NB), np.float32)
        stride = chunk - overlap
        with nn.no_grad():
            for j, st in enumerate(range(0, len(X), stride)):
                en = min(len(X), st + chunk)
                z = self.forward(nn.Tensor(X[None, st:en])).data[0]
                lo = 0 if j == 0 else overlap // 2
                hi = len(z) if en == len(X) else len(z) - overlap // 2
                out.append(z[lo:hi])
                if en == len(X):
                    break
        return np.concatenate(out, 0)[:len(X)]

    def separate(self, mid, side=None):
        """-> (speech, rest) float64 arrays, speech + rest == mid."""
        y = np.asarray(mid, np.float64); S = audio.stft(y)
        mk = mask_to_bins(self.mask(y, side))
        n = min(len(S), len(mk)); S = S[:n]; mk = mk[:n]
        speech = audio.istft(S * mk, len(y))
        return speech, y - speech

    def save(self, path, opt=None, step=0, extra=None):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        d = {k: v.data for k, v in self.p.items()}; d["step"] = np.array(step)
        for k, v in (extra or {}).items():
            d["extra_" + k] = np.asarray(v)
        if opt:
            d["opt_t"] = np.array(opt.t)
            for k, v in opt.m.items(): d["m_" + k] = v
            for k, v in opt.v.items(): d["v_" + k] = v
        np.savez_compressed(path + ".tmp.npz", **d); os.replace(path + ".tmp.npz", path)

    def load(self, path, opt=None):
        z = np.load(path)
        for k, v in self.p.items(): v.data[:] = z[k]
        if opt is not None and "opt_t" in z.files:
            opt.t = int(z["opt_t"])
            for k in opt.m: opt.m[k][:] = z["m_" + k]; opt.v[k][:] = z["v_" + k]
        self.extra = {k[6:]: z[k].copy() for k in z.files if k.startswith("extra_")}
        return int(z["step"]) if "step" in z.files else 0


def si_sdr(est, ref):
    est = np.asarray(est, np.float64); ref = np.asarray(ref, np.float64); n = min(len(est), len(ref)); est, ref = est[:n], ref[:n]
    est = est - est.mean(); ref = ref - ref.mean()
    a = (est @ ref) / max(ref @ ref, 1e-12); t = a * ref; e = est - t
    return float(min(10 * np.log10((t @ t + 1e-12) / (e @ e + 1e-12)), 50.0))        # capped: a mixture that already is the voice would give 150 dB and drown every average


def _batch(index0, n, seed, data, assignments, role):
    from .synth import sample
    X, T, W = [], [], []
    for i in range(n):
        mix, _, speech, foreign, det = sample(index0 + i, seed, data, True, assignments, role)
        x = features(mix, det.get("side")); irm, lw = target_mask(speech, foreign, len(x)); k = min(len(x), len(irm))
        w = np.clip((lw[:k] - np.percentile(lw[:k], 95) + 5.0) / 5.0, 0.02, 1.0).astype(np.float32)   # loud cells (within ~43 dB) count most
        if not speech.any():
            irm = np.zeros_like(irm)                                                               # no speech at all: suppress everything
        X.append(x[:k]); T.append(irm[:k]); W.append(w)
    k = min(len(x) for x in X)
    return np.stack([x[:k] for x in X]), np.stack([t[:k] for t in T]), np.stack([w[:k] for w in W])


def evaluate(model, seed, data, assignments, role="valid", count=16, offset=2000000):
    """SI-SDR of the separated speech against the clean voice stem, minus SI-SDR of the untouched mixture (improvement), per scenario."""
    from .synth import sample
    rows = []
    for vi in range(count):
        mix, _, speech, foreign, det = sample(offset + vi, seed + 7919, data, True, assignments, role)
        if not speech.any():
            continue
        est, _ = model.separate(mix, det.get("side"))
        rows.append((det["scenario"], si_sdr(est, speech), si_sdr(mix, speech)))
    out = {}
    for sc in sorted({r[0] for r in rows}):
        v = [(a, b) for s, a, b in rows if s == sc]
        out[sc] = dict(n=len(v), sisdr_after=float(np.mean([a for a, _ in v])), sisdr_before=float(np.mean([b for _, b in v])), improvement=float(np.mean([a - b for a, b in v])))
    allv = [(a, b) for _, a, b in rows]
    out["all_with_speech"] = dict(n=len(allv), improvement=float(np.mean([a - b for a, b in allv])) if allv else None,
                                  sisdr_after=float(np.mean([a for a, _ in allv])) if allv else None, sisdr_before=float(np.mean([b for _, b in allv])) if allv else None)
    return out


def train_separator(data, work, minutes, seed=0, steps=0, batch=8, log=print):
    from .synth import split_files, _source_paths
    root = os.path.join(work, "handler"); os.makedirs(os.path.join(root, "ckpt"), exist_ok=True)
    cp = os.path.join(root, "ckpt", "separator.npz")
    m = MaskSeparator(seed); opt = nn.Adam(m.p); step = m.load(cp, opt) if os.path.exists(cp) else 0
    paths = [p for g in _source_paths(os.path.abspath(data)).values() for p in g]
    assignments = split_files(paths, os.path.join(root, "state.json"))
    logp = os.path.join(root, "separator.tsv"); new = not os.path.exists(logp); t0 = time.time(); end = t0 + max(0, minutes * 60)
    losses = []; final = None
    with open(logp, "a", encoding="utf-8") as lg:
        if new: lg.write("step\telapsed_s\tloss\tlr\teval\n")
        while step < 200000 and ((len(losses) < steps) if steps else (time.time() < end)):
            X, T, W = _batch(step * batch, batch, seed, data, assignments, "train")
            opt.zero_grad(); pred = m.forward(nn.Tensor(X)); loss = weighted_l1(pred, T, W); loss.backward()
            step += 1; lr = 1e-3 * min(1.0, step / 100.0); opt.step(lr, 1.0); losses.append(float(loss.data)); ev = {}
            if step % 500 == 0:
                ev = evaluate(m, seed, data, assignments); final = ev; m.save(cp, opt, step)
                log(f"step {step} loss {np.mean(losses[-500:]):.4f} SI-SDR improvement {ev['all_with_speech']['improvement']}")
            lg.write(f"{step}\t{time.time()-t0:.2f}\t{float(loss.data):.6f}\t{lr:.6g}\t{json.dumps(ev, separators=(',', ':')) if ev else ''}\n"); lg.flush()
        m.save(cp, opt, step)
    if final is None:
        final = evaluate(m, seed, data, assignments)
    k = min(100, max(1, len(losses) // 3))          # first / last k steps of this run (k = 100 for long runs)
    return {"step": step, "loss_first_100": float(np.mean(losses[:k])) if losses else None, "loss_last_100": float(np.mean(losses[-k:])) if losses else None,
            "checkpoint": cp, "log": logp, "evaluation": final, "batch_size": batch}
