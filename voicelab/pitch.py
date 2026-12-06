"""NumPy-only F0 tracker (autocorrelation + dynamic programming). No external pitch library needed."""
import numpy as np
from scipy.ndimage import median_filter


def track_f0(y, sr=16000, step=0.01, fmin=65.0, fmax=500.0, voicing_threshold=0.45, silence_threshold=0.03):
    """Return (times, f0_hz, strength). f0 is 0.0 in unvoiced frames; strength is autocorrelation peak height in [0, 1]."""
    y = np.asarray(y, np.float64).reshape(-1)
    hop = max(1, int(round(step * sr)))
    win = int(round(3.0 * sr / fmin))
    win += win % 2
    n_frames = 1 + max(0, len(y) - 1) // hop
    times = np.arange(n_frames) * step
    if len(y) < 8:
        z = np.zeros(n_frames)
        return times, z, z.copy()
    pad = np.pad(y, (win // 2, win // 2 + hop))
    lag_min = max(2, int(sr / fmax))
    lag_max = min(win // 2 - 2, int(sr / fmin))
    nfft = 1 << int(np.ceil(np.log2(win * 2)))
    w = np.hanning(win)
    wac = np.fft.irfft(np.abs(np.fft.rfft(w, nfft)) ** 2)[:lag_max + 2]
    wac = wac / max(wac[0], 1e-12)
    global_peak = np.percentile(np.abs(y), 99.5) + 1e-12
    cand = []
    strength = np.zeros(n_frames)
    for i in range(n_frames):
        seg = pad[i * hop:i * hop + win]
        seg = seg - seg.mean()
        if np.abs(seg).max() < silence_threshold * global_peak * 0.5:
            cand.append([])
            continue
        x = seg * w
        ac = np.fft.irfft(np.abs(np.fft.rfft(x, nfft)) ** 2)[:lag_max + 2]
        if ac[0] <= 1e-12:
            cand.append([])
            continue
        r = ac / ac[0] / np.maximum(wac, 1e-3)
        found = []
        for lag in range(lag_min, lag_max):
            if r[lag] > r[lag - 1] and r[lag] >= r[lag + 1] and r[lag] > 0.2:
                a, b, c = r[lag - 1], r[lag], r[lag + 1]
                d = a - 2 * b + c
                off = 0.5 * (a - c) / d if abs(d) > 1e-12 else 0.0
                found.append((sr / (lag + off), float(min(1.0, b))))
        found.sort(key=lambda t: -t[1])
        cand.append(found[:6])
        if found:
            strength[i] = found[0][1]
    f0 = _viterbi(cand, voicing_threshold)
    f0 = _median_clean(f0)
    return times, f0, np.where(f0 > 0, strength, 0.0) if len(f0) else strength


def _viterbi(cand, vth, jump_cost=0.9, unvoiced_cost=None):
    n = len(cand)
    unv = vth if unvoiced_cost is None else unvoiced_cost
    states = []
    for c in cand:
        states.append([(0.0, 0.0)] + [(f, s) for f, s in c])
    cost = [np.zeros(len(s)) for s in states]
    back = [np.zeros(len(s), int) for s in states]
    for i, s in enumerate(states):
        local = np.array([unv if f == 0.0 else (1.0 - st) * 0.5 for f, st in s])
        if i == 0:
            cost[i] = local
            continue
        prev = states[i - 1]
        for j, (f, st) in enumerate(s):
            best, arg = 1e18, 0
            for k, (pf, _) in enumerate(prev):
                if f == 0.0 and pf == 0.0:
                    t = 0.0
                elif f == 0.0 or pf == 0.0:
                    t = 0.15
                else:
                    t = jump_cost * abs(np.log2(f / pf))
                v = cost[i - 1][k] + t
                if v < best:
                    best, arg = v, k
            cost[i][j] = best + local[j]
            back[i][j] = arg
    out = np.zeros(n)
    if n == 0:
        return out
    j = int(np.argmin(cost[-1]))
    for i in range(n - 1, -1, -1):
        out[i] = states[i][j][0]
        j = back[i][j]
    return out


def _median_clean(f0):
    f0 = f0.copy()
    v = f0 > 0
    if v.sum() < 5:
        return f0
    # drop isolated voiced frames shorter than 3 frames
    start = None
    for i in range(len(f0) + 1):
        on = i < len(f0) and f0[i] > 0
        if on and start is None:
            start = i
        if not on and start is not None:
            if i - start < 3:
                f0[start:i] = 0.0
            start = None
    v = f0 > 0
    if v.sum() >= 5:
        sm = median_filter(np.where(v, f0, np.median(f0[v])), size=3, mode="nearest")
        f0 = np.where(v, sm, 0.0)
    return f0


def fill_unvoiced(f0, default=None):
    """Interpolate F0 through unvoiced gaps (needed for continuous phase accumulation)."""
    f0 = np.asarray(f0, np.float64)
    v = f0 > 0
    if not v.any():
        return np.full(len(f0), default if default else 120.0)
    idx = np.arange(len(f0))
    return np.interp(idx, idx[v], f0[v])
