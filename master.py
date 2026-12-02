"""Playback mastering: loudness normalisation + look-ahead true-peak limiter (never clips).

    master(y) -> (y_out, report)
Use for LISTENING copies and model output only.  Never for training data (training audio keeps ONE constant
gain per session so that dynamics stay consistent).
"""
import numpy as np
from scipy.ndimage import minimum_filter1d
from scipy.signal import lfilter, resample_poly

FS = 16000


def _k_weight(y, fs=FS):
    """ITU-R BS.1770 K-weighting: high shelf (+4 dB) then 38 Hz high-pass (biquads via bilinear transform)."""
    G, Q, fc = 3.999843853973347, 0.7071752369554196, 1681.9744509555319
    K = np.tan(np.pi * fc / fs); Vh = 10 ** (G / 20); Vb = Vh ** 0.4996667741545416
    a0 = 1 + K / Q + K * K
    b = np.array([Vh + Vb * K / Q + K * K, 2 * (K * K - Vh), Vh - Vb * K / Q + K * K]) / a0
    a = np.array([1, 2 * (K * K - 1) / a0, (1 - K / Q + K * K) / a0])
    y = lfilter(b, a, y)
    Q2, fc2 = 0.5003270373238773, 38.13547087613982
    K = np.tan(np.pi * fc2 / fs); a0 = 1 + K / Q2 + K * K
    return lfilter(np.array([1, -2, 1]) / a0, np.array([1, 2 * (K * K - 1) / a0, (1 - K / Q2 + K * K) / a0]), y)


def loudness(y, fs=FS):
    """Integrated loudness in LUFS (BS.1770 gating: 400 ms blocks, 75% overlap, -70 abs / -10 LU rel)."""
    z = _k_weight(np.asarray(y, np.float64), fs)
    n, hop = int(0.4 * fs), int(0.1 * fs)
    if len(z) < n:
        return -70.0
    ms = np.array([np.mean(z[i:i + n] ** 2) for i in range(0, len(z) - n + 1, hop)])
    l = -0.691 + 10 * np.log10(ms + 1e-12)
    keep = l > -70
    if not keep.any():
        return -70.0
    rel = -0.691 + 10 * np.log10(ms[keep].mean()) - 10
    keep &= l > rel
    return float(-0.691 + 10 * np.log10(ms[keep].mean() + 1e-12))


def true_peak(y):
    return float(np.abs(resample_poly(y, 4, 1)).max())


def limit(y, ceiling_db=-1.0, lookahead_ms=5.0, release_ms=80.0, fs=FS):
    """Look-ahead limiter on the 4x-oversampled (true) peak.  Guarantees |y_out| <= ceiling."""
    c = 10 ** (ceiling_db / 20)
    n = len(y)
    up = np.abs(resample_poly(y, 4, 1))[:4 * n]
    need = np.minimum(1.0, c / np.maximum(up, 1e-9))
    need = need[:4 * (len(need) // 4)].reshape(-1, 4).min(1)
    need = np.concatenate([need, np.ones(n - len(need))])
    la = max(1, int(lookahead_ms * 1e-3 * fs))
    g = minimum_filter1d(need, size=2 * la + 1, mode="nearest")
    w = np.hanning(2 * la + 1); w /= w.sum()
    g = np.convolve(np.pad(g, la, mode="edge"), w, mode="valid")[:n]       # smooth attack, still <= need everywhere
    a = 1 - np.exp(-1.0 / (release_ms * 1e-3 * fs)); out = np.empty(n); prev = 1.0
    for i in range(n):                                                      # release: gain recovers slowly
        prev = min(g[i], prev + a * (1.0 - prev)); out[i] = prev
    z = y * out
    tp = true_peak(z)
    if tp > c * 1.0005:                                                     # safety net, should not trigger
        z = z * (c / tp)
    return z, out


def master(y, target_lufs=-18.0, ceiling_db=-1.0, max_gain_db=30.0, max_reduction_db=6.0, fs=FS):
    y = np.asarray(y, np.float64)
    L0 = loudness(y, fs); gain = float(np.clip(target_lufs - L0, -30, max_gain_db))
    for _ in range(4):
        z, g = limit(y * 10 ** (gain / 20), ceiling_db, fs=fs)
        L1, red = loudness(z, fs), -20 * np.log10(max(g.min(), 1e-6))
        if abs(target_lufs - L1) < 0.3 or red > max_reduction_db:
            break
        gain += target_lufs - L1
    rep = dict(input_lufs=round(L0, 1), output_lufs=round(L1, 1), applied_gain_db=round(gain, 1),
               input_peak_dbfs=round(20 * np.log10(np.abs(y).max() + 1e-12), 1),
               output_true_peak_dbfs=round(20 * np.log10(true_peak(z) + 1e-12), 1),
               max_limiter_reduction_db=round(red, 1), limited_fraction_pct=round(100 * float((g < 0.999).mean()), 1),
               clipped_samples=int((np.abs(z) >= 1.0).sum()))
    return z, rep
