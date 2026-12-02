"""Find repeated phrases (false starts, stumbles) inside ONE recording by audio self-similarity.

A repeated phrase shows up as a low-distance diagonal stripe in the frame-by-frame distance matrix
(cosine distance of cepstral features).  Speaking speed differs between the two repeats, so the stripe is
searched at several slopes (path-enhancing smoothing), and only voiced regions are compared.

    find_repeats(wav)  ->  list of Repeat(first=(t0,t1), second=(t0,t1), cost, tempo)
"""
from dataclasses import dataclass
import numpy as np
from scipy.fft import dct
from scipy.ndimage import binary_closing, binary_opening
from . import audio

HOP_S = audio.HOP / audio.SR
SLOPES = (0.7, 0.8, 0.9, 1.0, 1.1, 1.25, 1.4)


@dataclass
class Repeat:
    first: tuple      # seconds (start, end)  - earlier occurrence (candidate false start)
    second: tuple     # seconds (start, end)  - later occurrence
    cost: float       # mean cosine distance along the matched path (0 = identical, ~1 = unrelated)
    tempo: float      # speed of the 2nd relative to the 1st (>1: 2nd is slower)
    z: float          # how many robust standard deviations below the typical unrelated-pair cost


def _features(y):
    lm = audio.log_mel(y)
    c = dct(lm, type=2, axis=1, norm="ortho")[:, 1:14]
    c = (c - np.median(c, 0)) / (c.std(0) + 1e-6)
    return lm, c / (np.linalg.norm(c, axis=1, keepdims=True) + 1e-9)


def _voiced(lm, margin_db=7.0):
    """Speech-active frames: above the noise floor, short dropouts (stop closures, < ~110 ms) bridged."""
    e = 20 * np.log10(np.exp(lm).mean(1) + 1e-9)
    floor = np.median(e[e <= np.percentile(e, 10)])
    v = binary_opening(e > floor + margin_db, structure=np.ones(3))
    return binary_closing(v, structure=np.ones(7))


def find_repeats(y, win_s=0.5, min_gap_s=0.15, max_adjacent_s=2.5, max_cost=0.30, z_thresh=1.5, max_repeats=5):
    """Only ADJACENT repeats are reported (the 2nd starts within max_adjacent_s after the 1st window ends):
    that is the signature of a false start / stumble, whereas the same word recurring far apart is normal speech."""
    lm, c = _features(y)
    N = len(c)
    v = _voiced(lm)
    D = 1.0 - c @ c.T
    D[~v, :] = 1.0                       # voiced vs silence: no match
    D[:, ~v] = 1.0
    D[np.ix_(~v, ~v)] = 0.5              # silence vs silence: neutral (never decisive)
    L = int(round(win_s / HOP_S))
    gap = int(round(min_gap_s / HOP_S))
    pad = int(L * max(SLOPES)) + 2
    Dp = np.pad(D, ((0, L), (0, pad)), constant_values=1.0)
    vf = np.concatenate([v, np.zeros(L, bool)])
    # fraction of voiced frames in each length-L window
    csum = np.concatenate([[0], np.cumsum(vf)])
    vfrac = (csum[L:L + N] - csum[:N]) / L
    best = np.full((N, 3), np.inf)       # cost, j, slope index per start frame i  (adjacent repeats)
    best_all = np.full(N, np.inf)        # best cost against ANY later window: baseline for the z-score
    adj = int(round(max_adjacent_s / HOP_S))
    for si, s in enumerate(SLOPES):
        acc = np.zeros((N, N))
        for k in range(L):
            acc += Dp[k:k + N, int(round(k * s)):int(round(k * s)) + N]
        acc /= L
        ok = (vfrac[:, None] > 0.65) & (vfrac[None, :] > 0.65)
        jj = np.arange(N)[None, :]; ii = np.arange(N)[:, None]
        acc[~ok | (jj < ii + L + gap)] = np.inf
        best_all = np.minimum(best_all, acc.min(1))
        acc[jj > ii + L + adj] = np.inf
        j = acc.argmin(1); cst = acc[np.arange(N), j]
        upd = cst < best[:, 0]
        best[upd] = np.stack([cst[upd], j[upd], np.full(upd.sum(), si)], 1)
    finite = best_all[np.isfinite(best_all)]
    if len(finite) < 5:
        return []
    med = np.median(finite); mad = np.median(np.abs(finite - med)) * 1.4826 + 1e-6
    z = (med - best[:, 0]) / mad
    out, used = [], np.zeros(N, bool)
    for i in np.argsort(best[:, 0]):
        if not np.isfinite(best[i, 0]) or best[i, 0] > max_cost or z[i] < z_thresh or used[i] or len(out) >= max_repeats:
            continue
        j, s = int(best[i, 1]), SLOPES[int(best[i, 2])]
        # extend the stripe backwards / forwards while frames still match
        def fd(a, b): return D[a, b] if 0 <= a < N and 0 <= b < N else 1.0
        thr = max(0.5, best[i, 0] + 0.15)
        k0 = 0
        while fd(i - (k0 + 1), j - int(round((k0 + 1) * s))) < thr and v[max(i - k0 - 1, 0)] and k0 < 200: k0 += 1
        k1 = L
        while fd(i + k1, j + int(round(k1 * s))) < thr and v[min(i + k1, N - 1)] and k1 < 400: k1 += 1
        a0, a1 = i - k0, i + k1
        b0, b1 = j - int(round(k0 * s)), j + int(round(k1 * s))
        used[max(0, a0 - L // 2):min(N, a1 + L // 2)] = True
        out.append(Repeat((a0 * HOP_S, a1 * HOP_S), (b0 * HOP_S, b1 * HOP_S), float(best[i, 0]), float(s), float(z[i])))
    out.sort(key=lambda r: r.first[0])
    return out
