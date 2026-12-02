"""Listening test: does a finer spectral representation make reconstructed speech clearer?"""
import sys, os
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from voicelab import audio, master
import vocoder_lab as V

def build(y):
    out = {"A_original": y}
    for nm in (64, 128, 256):
        lm = audio.log_mel(y, nm)
        out[f"mel{nm}_fgla100"] = audio.fgla(audio.mel_to_mag(lm), None, 100)
    out["linear513_fgla100_upper_bound"] = audio.fgla(np.abs(audio.stft(y)), None, 100)
    return out

if __name__ == "__main__":
    for tag, path in (("voice013", sys.argv[1]), ("voice012", sys.argv[2])):
        y = audio.read_wav(path); L = audio.HOP * (len(audio.log_mel(y)) - 1); y = y[:L]
        res = build(y); print(tag, "(LSD to original in dB, 0-4 kHz, lower = closer)")
        for k, w in res.items():
            print(f"   {k:34s} LSD {V.lsd(y, w):5.1f}")
            z, _ = master.master(w, -18.0, -1.0)
            audio.wavfile.write(f"{sys.argv[3]}/{tag}_{k}.wav", audio.SR, (z * 32767).astype(np.int16))
