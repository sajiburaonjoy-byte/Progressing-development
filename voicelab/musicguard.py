"""Music/instrument detector for recordings that are supposed to be clean speech (NumPy only).

Why it exists: a speaker recording can still hold stretches of background music or an outro jingle. Such a stretch
has partials that stay at the same frequency for seconds (speech harmonics glide), and the pitch tracker happily
reports the bass note as a speaker's F0. If those frames are used as 'speech' they ruin the tone transfer and the
sound selection (the radio-station garble heard in the listening samples).

music_frame_mask(y) -> True for every STFT frame inside a music-like stretch of at least MIN_SECONDS.
Calibrated on real data: speech windows 0.10-0.13 line structure, the 7 s outro jingle of speaker4 0.31-0.41."""
import numpy as np
from scipy.ndimage import uniform_filter1d, median_filter, binary_dilation

from . import audio

THRESHOLD = 0.22
MIN_SECONDS = 1.5
GAP_SECONDS = 0.3
DILATE_SECONDS = 0.25
_FPS = audio.SR / audio.HOP


def line_structure(y):
    """Per STFT frame: how strongly the half-second average spectrum shows fixed-frequency lines (sustained partials)."""
    S = np.abs(audio.stft(np.asarray(y, np.float64))) + 1e-9
    lo, hi = int(150 / (audio.SR / audio.N_FFT)), int(5000 / (audio.SR / audio.N_FFT))
    L = np.log(S[:, lo:hi])
    averaged = uniform_filter1d(L, 32, axis=0, mode="nearest")
    base = median_filter(averaged, size=(1, 25), mode="nearest")
    return np.maximum(averaged - base, 0.0).mean(1)


def _runs(flag, min_len):
    out, start = [], None
    for i, f in enumerate(list(flag) + [False]):
        if f and start is None:
            start = i
        if not f and start is not None:
            if i - start >= min_len:
                out.append((start, i))
            start = None
    return out


def music_frame_mask(y, n_frames=None, threshold=THRESHOLD):
    ls = line_structure(y)
    n = len(ls) if n_frames is None else int(n_frames)
    flag = ls > threshold
    gap = int(GAP_SECONDS * _FPS)
    if gap > 0 and flag.any():
        flag = binary_dilation(flag, np.ones(gap + 1, bool))
        flag = ~binary_dilation(~flag, np.ones(gap + 1, bool))
    mask = np.zeros(len(ls), bool)
    for a, b in _runs(flag, int(MIN_SECONDS * _FPS)):
        mask[a:b] = True
    d = int(DILATE_SECONDS * _FPS)
    if d > 0 and mask.any():
        mask = binary_dilation(mask, np.ones(2 * d + 1, bool))
    if len(mask) < n:
        mask = np.pad(mask, (0, n - len(mask)))
    return mask[:n]
