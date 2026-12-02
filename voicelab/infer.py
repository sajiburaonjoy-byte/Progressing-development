"""text -> wav.   python -m voicelab.infer --ckpt CKPT --text "..." --out out.wav"""
import argparse
import json
import numpy as np
from . import audio, master as _master, text
from .model import VoiceModel


def load_model(ckpt):
    z = np.load(ckpt)
    meta = json.loads(bytes(z["meta"]).decode())
    m = VoiceModel(meta["cfg"])
    if "spk_mean" in meta:
        m.spk_mean, m.spk_rate = np.array(meta["spk_mean"], np.float32), np.array(meta["spk_rate"], np.float32)
    for k in m.p:
        m.p[k].data = z["p/" + k].astype(m.p[k].data.dtype)
    return m, np.array(meta["mel_mean"], np.float32), np.array(meta["mel_std"], np.float32)


def synthesize(model, mean, std, s, speed=1.0, gl_iters=100, loudness_master=True, **infer_kw):
    """text -> wav.  Fast Griffin-Lim vocoder, then loudness normalisation + true-peak limiter (never clips)."""
    mel, durs = model.infer(text.encode(s), speed, **infer_kw)
    lm = mel * std + mean
    wav = audio.fgla(audio.mel_to_mag(lm), None, gl_iters)
    if loudness_master:
        wav, _ = _master.master(wav, -18.0, -1.0)
    return wav, lm, durs


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True); ap.add_argument("--text", required=True)
    ap.add_argument("--out", default="out.wav"); ap.add_argument("--speed", type=float, default=1.0)
    a = ap.parse_args()
    m, mean, std = load_model(a.ckpt)
    wav, _, _ = synthesize(m, mean, std, a.text, a.speed)
    audio.write_wav(a.out, wav)
    print("wrote", a.out)
