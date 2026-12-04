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
    for k in m.p:
        m.p[k].data = z["p/" + k].astype(m.p[k].data.dtype)
    return m, np.array(meta["mel_mean"], np.float32), np.array(meta["mel_std"], np.float32)


def synthesize(model, mean, std, s, speed=1.0, gl_iters=100, loudness_master=True, **infer_kw):
    """text -> wav.  Fast Griffin-Lim vocoder, then loudness normalisation + true-peak limiter (never clips)."""
    mel, durs = model.infer(text.encode(s), speed, **infer_kw)
    lm = audio.smooth_log_mel(mel * std + mean, sigma=0.55)
    wav = audio.fgla(audio.mel_to_mag(lm), None, gl_iters)
    if loudness_master:
        wav, _ = _master.master(wav, -18.0, -1.0)
    return wav, lm, durs


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True); ap.add_argument("--text", required=True)
    ap.add_argument("--out", default="out.wav"); ap.add_argument("--speed", type=float, default=1.0)
    ap.add_argument("--style-ref", help="reference WAV: only its speaker-neutral speaking style/tone is used")
    ap.add_argument("--ref-frames-per-token", type=float, default=6.0)
    a = ap.parse_args()
    m, mean, std = load_model(a.ckpt)
    kw = {}
    if m.cfg["style"]:
        if not a.style_ref:
            ap.error("this model learns style only; supply --style-ref (speaker identity is not supported)")
        ref = audio.log_mel(audio.read_wav(a.style_ref))
        kw = dict(ref_mel=(ref - mean) / std, ref_frames_per_token=a.ref_frames_per_token)
    wav, _, _ = synthesize(m, mean, std, a.text, a.speed, **kw)
    audio.write_wav(a.out, wav)
    print("wrote", a.out)
