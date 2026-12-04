"""Emulation check: a speech model trained only on clean voices re-creates every frame of the input as speech would be;
what the model cannot re-create (the residual) is foreign (music, effect, another sound). No fixed threshold: frames are ranked
by residual and judged against the file's own distribution.
  python -m voicelab.handler.emulate CKPT AUDIO_FLAC_OR_WAV
"""
import numpy as np
from .. import audio, nn, preprocess, stage1
from ..unitlab import UnitAE

T = stage1.T


def load_emulator(ckpt, K=96, stride=1):
    import json
    cfg = json.loads(bytes(np.load(ckpt)["meta"]).decode()).get("cfg", {})
    kw = {k: v for k, v in cfg.items() if k in ("n_mels", "d", "dz", "K", "stride", "levels", "smooth", "unit_stride")} or dict(K=K, stride=stride)
    m = UnitAE(**kw); meta = m.load(ckpt, nn.Adam(m.p))
    return m, np.array(meta["mean"], np.float32), np.array(meta["std"], np.float32)


def prepare(y, denoise=1.0):
    d = preprocess.denoise_long(y, denoise)[0] if denoise > 0 else y
    lm = stage1.mel_long(d); act, off = stage1.activity(lm)
    return lm, act, off


def residual(m, mean, std, lm, off, hop=64, batch=16):
    """per-frame residual (T_frames,) and per-bin residual (T_frames, 64) between the input and its emulation as clean speech"""
    x = ((lm - off) - mean) / std; n = len(x)
    pad = np.concatenate([x, np.repeat(x[-1:], (-n) % hop + T, 0)])
    starts = list(range(0, len(pad) - T + 1, hop)); acc = np.zeros_like(pad); w = np.zeros(len(pad))
    tri = np.minimum(np.arange(1, T + 1), np.arange(T, 0, -1)).astype(np.float32)[:, None]
    for k in range(0, len(starts), batch):
        ss = starts[k:k + batch]; xb = np.stack([pad[s:s + T] for s in ss]); _, rec = stage1.quantize(m, xb)
        L = min(rec.shape[1], T)
        for s, r, xx in zip(ss, rec, xb):
            acc[s:s + L] += np.abs(r[:L] - xx[:L]) * tri[:L]; w[s:s + L] += tri[:L, 0]
    res = acc / np.maximum(w, 1e-9)[:, None]
    return res.mean(1)[:n], res[:n]


def auc(pos, neg):
    v = np.concatenate([pos, neg]); r = v.argsort().argsort() + 1.0
    return float((r[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


if __name__ == "__main__":
    import sys
    m, mean, std = load_emulator(sys.argv[1]); lm, act, off = prepare(preprocess.load_any(sys.argv[2]))
    e, _ = residual(m, mean, std, lm, off)
    print("frames", len(e), "residual percentiles 10/50/90/99:", np.percentile(e, [10, 50, 90, 99]).round(3))
