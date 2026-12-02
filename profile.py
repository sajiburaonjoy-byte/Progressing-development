"""Measured style/parameter profile of a recording (no labels needed).

    profile(wav, text=None) -> dict with: pitch (YIN), pace, energy, brightness, pauses, noise (A-weighted)
Everything is computed from the signal; `text` only adds characters-per-second.
"""
import json
import sys
import numpy as np
from . import audio

SR = audio.SR


def yin(y, fmin=70.0, fmax=400.0, frame=640, hop=160, thr=0.15):
    """YIN pitch tracker. Returns (times_s, f0_hz, aperiodicity); f0=0 where unvoiced."""
    tau_min, tau_max = int(SR / fmax), int(SR / fmin)
    n = (len(y) - frame - tau_max) // hop
    f0 = np.zeros(max(n, 0)); ap = np.ones(max(n, 0))
    for k in range(max(n, 0)):
        x = y[k * hop:k * hop + frame + tau_max]
        if np.abs(x[:frame]).max() < 1e-3:
            continue
        fft = np.fft.rfft(x, 2 * len(x))
        acf = np.fft.irfft(fft * np.conj(fft))[:tau_max + 1]
        cs = np.concatenate([[0], np.cumsum(x ** 2)])
        e0 = cs[frame] - cs[0]
        d = np.zeros(tau_max + 1)
        for t in range(1, tau_max + 1):           # difference function d(t) = e0 + e_t - 2 acf(t)
            d[t] = e0 + (cs[t + frame] - cs[t]) - 2 * acf[t]
        cm = np.ones_like(d); run = np.cumsum(d[1:])
        cm[1:] = d[1:] * np.arange(1, tau_max + 1) / np.maximum(run, 1e-12)
        t = tau_min
        while t < tau_max and cm[t] > thr:
            t += 1
        if t >= tau_max:
            continue
        while t + 1 < tau_max and cm[t + 1] < cm[t]:
            t += 1
        a, b, c = cm[t - 1], cm[t], cm[t + 1]
        t_ref = t + 0.5 * (a - c) / max(a - 2 * b + c, 1e-9)
        f0[k], ap[k] = SR / t_ref, b
    return np.arange(len(f0)) * hop / SR, f0, ap


def a_weight_power(f):
    f2 = np.maximum(f, 1.0) ** 2
    ra = (12194 ** 2 * f2 ** 2) / ((f2 + 20.6 ** 2) * np.sqrt((f2 + 107.7 ** 2) * (f2 + 737.9 ** 2)) * (f2 + 12194 ** 2))
    return ra ** 2 * 10 ** 0.2


def profile(y, text=None):
    S = np.abs(audio.stft(y)); P = S ** 2 / audio.N_FFT ** 2 * 2
    f = np.fft.rfftfreq(audio.N_FFT, 1 / SR); W = a_weight_power(f)
    e = P.sum(1); valid = e > 1e-12
    q = valid & (e <= np.percentile(e[valid], 12))
    db = lambda x: 10 * np.log10(x + 1e-20)
    edb = db(e)
    floor = np.median(edb[q])
    speech = valid & (edb > floor + 10)
    sp_hi = valid & (edb >= np.percentile(edb[valid], 70))
    # pitch
    _, f0, ap = yin(y); v = f0 > 0
    semis = 12 * np.log2(f0[v] / np.median(f0[v])) if v.sum() > 10 else np.zeros(1)
    # pauses: runs of non-speech frames >= 120 ms between speech
    ns = ~speech; runs = []; c = 0
    for i, x in enumerate(ns):
        if x: c += 1
        else:
            if c: runs.append((i - c, c)); c = 0
    first, last = np.argmax(speech), len(speech) - np.argmax(speech[::-1])
    pauses = [c * audio.HOP / SR for s, c in runs if s > first and s + c < last and c * audio.HOP / SR >= 0.12]
    voiced_t = speech.sum() * audio.HOP / SR
    nz = P[q].mean(0); sg = P[sp_hi].mean(0)
    cent = (S[speech] * f).sum(1) / np.maximum(S[speech].sum(1), 1e-9)
    out = dict(
        duration_s=round(len(y) / SR, 2), speech_s=round(voiced_t, 2),
        f0_median_hz=round(float(np.median(f0[v])), 1) if v.any() else None,
        f0_p10_p90_hz=[round(float(np.percentile(f0[v], 10)), 1), round(float(np.percentile(f0[v], 90)), 1)] if v.any() else None,
        f0_range_semitones_p10_p90=round(float(np.percentile(semis, 90) - np.percentile(semis, 10)), 2),
        voiced_fraction_of_speech=round(float(v.sum() * 160 / SR / max(voiced_t, 1e-3)), 2),
        speech_level_dba=round(float(db((sg * W).sum())), 1),
        dynamic_range_db_p10_p90=round(float(np.percentile(edb[speech], 90) - np.percentile(edb[speech], 10)), 1),
        brightness_centroid_hz=round(float(np.median(cent)), 0),
        pauses_per_10s=round(10 * len(pauses) / max(voiced_t, 1e-3), 2),
        mean_pause_s=round(float(np.mean(pauses)), 2) if pauses else 0.0,
        noise_floor_dba=round(float(db((nz * W).sum())), 1),
        snr_a_weighted_db=round(float(db((sg * W).sum()) - db((nz * W).sum())), 1),
        noise_share_below_300hz=round(float(nz[f < 300].sum() / nz.sum()), 2),
    )
    if text:
        n = len(" ".join(text.split()))
        out["chars_per_s_over_speech"] = round(n / max(voiced_t, 1e-3), 1)
    return out


if __name__ == "__main__":
    print(json.dumps(profile(audio.read_wav(sys.argv[1])), indent=1, ensure_ascii=False))
