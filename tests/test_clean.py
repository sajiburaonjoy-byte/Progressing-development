"""Denoiser check on synthetic speech + several kinds of room noise: noise floor must drop, speech level must stay.
python tests/test_clean.py"""
import os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from voicelab import preprocess as pp
from test_stage1 import fake_speech, SR


REF = fake_speech(130, 1.0, 40, 3)


def lsd(a, b):
    from voicelab import audio
    A, B = np.log(np.abs(audio.stft(a)) + 1e-4), np.log(np.abs(audio.stft(b)) + 1e-4)
    act = np.abs(audio.stft(b)).mean(1) > 0.3 * np.abs(audio.stft(b)).mean(1).max()
    return float(np.abs(A[act] - B[act]).mean())


def noisy(kind, level_db, seed=0):
    sp = REF; rng = np.random.default_rng(seed); n = len(sp); t = np.arange(n) / SR
    if kind == "white":
        nz = rng.normal(0, 1, n)
    elif kind == "hum":
        nz = np.sin(2 * np.pi * 50 * t) + 0.5 * np.sin(2 * np.pi * 150 * t) + 0.2 * rng.normal(0, 1, n)
    else:
        nz = np.cumsum(rng.normal(0, 1, n)); nz -= np.convolve(nz, np.ones(400) / 400, "same")
    nz = nz / np.sqrt((nz ** 2).mean()) * 10 ** (level_db / 20)
    return sp + nz


def sdr(x):
    return 10 * np.log10((REF ** 2).sum() / ((x[:len(REF)] - REF[:len(x)]) ** 2).sum())


def main():
    for kind, lvl, must_gain in (("white", -60, False), ("white", -55, False), ("white", -45, True), ("white", -35, True),
                                 ("hum", -40, True), ("rumble", -38, True)):
        y = noisy(kind, lvl); d, used = pp.denoise_long(y); b = pp.level_stats(y); c = pp.level_stats(d)
        before, after = sdr(y), sdr(d)
        print(f"{kind:7s} {lvl} dBFS: strength {used[0]:.2f}, SNR {b[1]-b[0]:.1f} -> {c[1]-c[0]:.1f} dB, "
              f"distance to the clean original {before:.1f} -> {after:.1f} dB SDR")
        if must_gain:
            assert after > before + 1.0, (kind, lvl, before, after)
        else:
            assert after > before - 0.7, (kind, lvl, before, after)
    print("clean OK")


if __name__ == "__main__":
    main()
