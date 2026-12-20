import numpy as np
import soundfile as sf
from dataclasses import dataclass
from math import gcd
from scipy.fft import dct
from scipy.signal import find_peaks, resample_poly

from voicelab.pitch import track_f0

SR = 16000
HOP = 160
WIN = 400
NFFT = 512
STEP = HOP / SR
CONTENT_DIM = 10
PAUSE_FRAMES = 12
N_MELS = 24

_HANN = np.hanning(WIN).astype(np.float32)
_FREQS = np.fft.rfftfreq(NFFT, 1.0 / SR)
_NUC_BAND = (_FREQS >= 300) & (_FREQS <= 3000)
_HF_BAND = _FREQS >= 4000


def load_audio(path, max_sec=None):
    y, sr = sf.read(path, dtype="float32", always_2d=True)
    y = y.mean(1)
    if sr != SR:
        g = gcd(SR, sr)
        y = resample_poly(y, SR // g, sr // g).astype(np.float32)
    if max_sec:
        y = y[: int(max_sec * SR)]
    return y


def _mel_filters():
    def hz2mel(f):
        return 2595.0 * np.log10(1.0 + f / 700.0)

    def mel2hz(m):
        return 700.0 * (10.0 ** (m / 2595.0) - 1.0)

    pts = mel2hz(np.linspace(hz2mel(60.0), hz2mel(7600.0), N_MELS + 2))
    bins = np.floor((NFFT + 1) * pts / SR).astype(int)
    fb = np.zeros((N_MELS, NFFT // 2 + 1))
    for i in range(N_MELS):
        l, c, r = bins[i], bins[i + 1], bins[i + 2]
        c = max(c, l + 1)
        r = max(r, c + 1)
        fb[i, l:c] = (np.arange(l, c) - l) / (c - l)
        fb[i, c:r] = (r - np.arange(c, r)) / (r - c)
    return fb


_FB = _mel_filters()


def spectra(y):
    n = 1 + max(0, len(y) - WIN) // HOP
    e_db = np.zeros(n)
    e_nuc = np.zeros(n)
    e_hf = np.zeros(n)
    logmel = np.zeros((n, N_MELS))
    idx_base = np.arange(WIN)[None, :]
    for a in range(0, n, 8000):
        b = min(n, a + 8000)
        idx = idx_base + HOP * np.arange(a, b)[:, None]
        x = y[idx] * _HANN
        p = np.abs(np.fft.rfft(x, NFFT, axis=1)) ** 2
        e_db[a:b] = 10 * np.log10(p.sum(1) + 1e-10)
        e_nuc[a:b] = 10 * np.log10(p[:, _NUC_BAND].sum(1) + 1e-10)
        e_hf[a:b] = 10 * np.log10(p[:, _HF_BAND].sum(1) + 1e-10)
        logmel[a:b] = np.log(p @ _FB.T + 1e-8)
    return e_db, e_nuc, e_hf, logmel


def _smooth(x, k):
    if k <= 1:
        return x
    pad = np.pad(x, (k // 2, k - 1 - k // 2), mode="edge")
    return np.convolve(pad, np.ones(k) / k, mode="valid")


def _longest_run(seg):
    best = (0, 0)
    start = None
    for i, v in enumerate(seg):
        if v and start is None:
            start = i
        if (not v or i == len(seg) - 1) and start is not None:
            end = i if not v else i + 1
            if end - start > best[1] - best[0]:
                best = (start, end)
            start = None
    return best


@dataclass
class UnitTrack:
    onset: np.ndarray
    offset: np.ndarray
    content: np.ndarray
    f0_med: np.ndarray
    f0_start: np.ndarray
    f0_end: np.ndarray
    energy_db: np.ndarray
    pause: np.ndarray
    voiced_f0: np.ndarray
    e_ref: float

    def __len__(self):
        return len(self.onset)

    def save(self, path):
        np.savez_compressed(path, **self.__dict__)

    @classmethod
    def load(cls, path):
        z = np.load(path)
        return cls(**{k: (float(z[k]) if k == "e_ref" else z[k]) for k in z.files})


def extract_units(y):
    if len(y) < WIN * 4:
        return None
    e_db, e_nuc, e_hf, logmel = spectra(y)
    n = len(e_db)
    _, f0, _ = track_f0(y, SR, STEP)
    f0 = np.asarray(f0, float)
    f0 = np.pad(f0, (0, max(0, n - len(f0))))[:n]

    lo, hi = np.percentile(e_db, [5, 95])
    if hi - lo < 6.0:
        return None
    silent = e_db < lo + 0.2 * (hi - lo)
    ns = np.flatnonzero(~silent)
    if len(ns) < 20:
        return None
    en = _smooth(e_nuc, 7)
    masked = np.where(silent, en.min(), en)
    peaks, _ = find_peaks(masked, distance=8, prominence=3.0)
    if len(peaks) < 3:
        return None

    mfcc = dct(logmel, type=2, axis=1, norm="ortho")[:, 2:10]
    mu = mfcc[~silent].mean(0)
    sd = mfcc[~silent].std(0) + 1e-6
    cm = (mfcc - mu) / sd

    k = len(peaks)
    onset = np.zeros(k, int)
    offset = np.zeros(k, int)
    pause = np.zeros(k)
    for i in range(k - 1):
        a, b = peaks[i], peaks[i + 1]
        rs, re = _longest_run(silent[a:b + 1])
        if re - rs >= PAUSE_FRAMES:
            offset[i] = a + rs
            onset[i + 1] = a + re
            pause[i] = (re - rs) * STEP
        else:
            v = a + int(np.argmin(en[a:b + 1]))
            offset[i] = v
            onset[i + 1] = v
    onset[0] = max(ns[0], peaks[0] - 30)
    offset[-1] = min(ns[-1], peaks[-1] + 30)

    content = np.zeros((k, CONTENT_DIM))
    f0_med = np.zeros(k)
    f0_start = np.zeros(k)
    f0_end = np.zeros(k)
    energy = np.zeros(k)
    for i in range(k):
        a = onset[i]
        b = max(offset[i], a + 2)
        p = peaks[i]
        core = slice(max(p - 2, 0), min(p + 3, n))
        content[i, :8] = cm[core].mean(0)
        v = f0[a:b]
        content[i, 8] = float((v > 0).mean())
        content[i, 9] = float((e_hf[a:b] - e_db[a:b]).mean()) / 10.0
        v = v[v > 0]
        if len(v) >= 4:
            f0_med[i] = np.median(v)
            f0_start[i] = np.median(v[:3])
            f0_end[i] = np.median(v[-3:])
        energy[i] = e_db[core].mean()

    return UnitTrack(
        onset=onset * STEP, offset=offset * STEP, content=content, f0_med=f0_med,
        f0_start=f0_start, f0_end=f0_end, energy_db=energy, pause=pause,
        voiced_f0=f0[(f0 > 0) & ~silent].astype(np.float32),
        e_ref=float(np.percentile(e_db[~silent], 90)),
    )


def speaker_reference(tracks):
    voiced = np.concatenate([t.voiced_f0 for t in tracks]) if tracks else np.zeros(0)
    tonic = float(np.median(voiced)) if len(voiced) else 150.0
    e_ref = float(np.median([t.e_ref for t in tracks])) if tracks else 60.0
    return tonic, e_ref


STYLE_DIM_IN = 6


@dataclass
class NormTrack:
    content: np.ndarray
    length: np.ndarray
    has_pause: np.ndarray
    pause_len: np.ndarray
    pitch: np.ndarray
    slope: np.ndarray
    voiced: np.ndarray
    energy: np.ndarray

    def __len__(self):
        return len(self.length)

    def sub(self, a, b):
        return NormTrack(**{k: v[a:b] for k, v in self.__dict__.items()})


def normalize(t, tonic, e_ref):
    voiced = (t.f0_med > 0) & (t.f0_start > 0) & (t.f0_end > 0)
    safe = lambda x: np.where(x > 0, x, 1.0)
    pitch = np.where(voiced, 12 * np.log2(safe(t.f0_med) / tonic), 0.0)
    slope = np.where(voiced, 12 * np.log2(safe(t.f0_end) / safe(t.f0_start)), 0.0)
    return NormTrack(
        content=t.content.astype(np.float32),
        length=np.log(np.maximum(t.offset - t.onset, 0.02)).astype(np.float32),
        has_pause=(t.pause > 0).astype(np.float32),
        pause_len=np.log1p(t.pause / 0.05).astype(np.float32),
        pitch=pitch.astype(np.float32),
        slope=np.clip(slope, -12, 12).astype(np.float32),
        voiced=voiced.astype(np.float32),
        energy=(t.energy_db - e_ref).astype(np.float32),
    )
