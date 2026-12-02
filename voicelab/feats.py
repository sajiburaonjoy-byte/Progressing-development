"""Streaming 85-dimensional audio features. Run with handler analyze or import frame_features."""
import os
import numpy as np
from .. import audio


def load_pair(path):
    y = audio.read_wav(path) if path.lower().endswith(".wav") else _load_flac(path)
    sidep = path[:-5] + ".side.flac" if path.endswith(".flac") else path + ".side.flac"
    side = _load_flac(sidep) if os.path.exists(sidep) else None
    return y, side


def _load_flac(path):
    from ..preprocess import load_any
    return np.asarray(load_any(path), np.float64)


def _frame_block(y, start, stop):
    """STFT frames [start, stop), using the same reflect padding as audio.stft."""
    n = len(y)
    if n == 0:
        return np.zeros((0, audio.N_FFT // 2 + 1), np.complex128)
    pad = audio.N_FFT // 2
    yp = np.pad(y, (pad, pad), mode="reflect") if n > 1 else np.pad(y, (pad, pad), mode="edge")
    ix = np.arange(start, stop, dtype=np.int64)[:, None] * audio.HOP + np.arange(audio.N_FFT, dtype=np.int64)[None, :]
    return np.fft.rfft(yp[ix] * audio.WIN, axis=1)


def _harmonicity(y, start, stop):
    out = np.zeros(stop - start, np.float32)
    pad = audio.N_FFT // 2
    yp = np.pad(y, (pad, pad), mode="reflect") if len(y) > 1 else np.pad(y, (pad, pad), mode="edge")
    for a in range(start, stop, 4000):
        b = min(stop, a + 4000)
        ix = np.arange(a, b, dtype=np.int64)[:, None] * audio.HOP + np.arange(audio.N_FFT, dtype=np.int64)[None, :]
        frames = yp[ix]
        spec = np.fft.rfft(frames * np.hanning(audio.N_FFT), n=2048, axis=1)
        ac = np.fft.irfft(np.abs(spec) ** 2, n=2048, axis=1)[:, :229]
        ac /= np.maximum(ac[:, :1], 1e-12)
        out[a - start:b - start] = np.max(ac[:, 32:229], axis=1)
    return out


def frame_features(mid, side=None, return_stft=False, chunk_seconds=30):
    """Return (T,85) float32 features; memory use is bounded by the requested chunk size."""
    y = np.asarray(mid, np.float64).reshape(-1)
    if len(y) == 0:
        empty = np.zeros((0, 85), np.float32)
        return (empty, np.zeros((0, 513), np.complex128), None) if return_stft else empty
    q = None if side is None else np.asarray(side, np.float64).reshape(-1)
    if q is not None and len(q) != len(y):
        raise ValueError("mid and side must have identical sample counts")
    frames = 1 + len(y) // audio.HOP
    block = max(1, int(chunk_seconds * audio.SR / audio.HOP))
    mel_parts, stereo_parts, flag_parts = [], [], []
    energy_parts, flat_parts, flux_parts, mean_mag_parts = [], [], [], []
    stft_parts, side_parts = [], []
    prev_mag = None
    for start in range(0, frames, block):
        stop = min(frames, start + block)
        S = _frame_block(y, start, stop)
        mag = np.abs(S)
        lm = np.log(np.maximum(mag @ audio.FB.T, 1e-5))
        mel_parts.append(lm.astype(np.float32))
        mean_mag_parts.append(mag.mean(axis=1).astype(np.float32))
        if q is None:
            stereo_parts.append(np.zeros((stop-start, 16), np.float32))
            flag_parts.append(np.zeros((stop-start, 1), np.float32))
        else:
            SQ = _frame_block(q, start, stop)
            sm = np.abs(SQ)
            em = ((mag ** 2) @ audio.FB.T).reshape(-1, 16, 4).sum(axis=2)
            es = ((sm ** 2) @ audio.FB.T).reshape(-1, 16, 4).sum(axis=2)
            ratio = np.clip(10*np.log10((es+1e-10)/(em+1e-10)), -60, 6)/30 + 1
            stereo_parts.append(ratio.astype(np.float32))
            flag_parts.append(np.ones((stop-start, 1), np.float32))
            if return_stft:
                side_parts.append(SQ)
        pad = audio.N_FFT // 2
        yp = np.pad(y, (pad, pad), mode="reflect") if len(y) > 1 else np.pad(y, (pad, pad), mode="edge")
        ix = np.arange(start, stop, dtype=np.int64)[:, None] * audio.HOP + np.arange(audio.N_FFT, dtype=np.int64)[None, :]
        time_frames = yp[ix]
        rms = np.sqrt(np.mean(time_frames ** 2, axis=1) + 1e-12)
        energy_parts.append((20*np.log10(rms+1e-12)).astype(np.float32))
        flat_parts.append((np.exp(np.mean(np.log(mag+1e-8), axis=1))/(np.mean(mag+1e-8, axis=1))).astype(np.float32))
        prev = prev_mag
        if prev is None:
            flux = np.maximum(0, np.diff(mag, axis=0, prepend=mag[:1])).mean(1)
        else:
            flux = np.maximum(0, np.diff(np.vstack([prev[None, :], mag]), axis=0)).mean(1)
        flux_parts.append((flux/(mag.mean(1)+1e-8)).astype(np.float32))
        prev_mag = mag[-1].copy()
        if return_stft:
            stft_parts.append(S)
    lm = np.concatenate(mel_parts, axis=0)
    stereo = np.concatenate(stereo_parts, axis=0)
    flag = np.concatenate(flag_parts, axis=0)
    db = np.concatenate(energy_parts)
    mean_mag = np.concatenate(mean_mag_parts)
    flat = np.concatenate(flat_parts)
    flux = np.concatenate(flux_parts)
    active = mean_mag > np.percentile(mean_mag, 30)
    offset = np.median(lm[active], axis=0) if active.any() else np.median(lm, axis=0)
    lm = (lm - offset).astype(np.float32)
    rel = ((db - np.percentile(db, 95))/60).astype(np.float32)
    harm = np.concatenate([_harmonicity(y, a, min(frames, a+block)) for a in range(0, frames, block)])[:, None]
    X = np.concatenate([lm, stereo, harm, flag, rel[:, None], flat[:, None], flux[:, None]], axis=1).astype(np.float32)
    if X.shape[1] != 85:
        raise RuntimeError(f"feature width invariant failed: {X.shape[1]}")
    if return_stft:
        S = np.concatenate(stft_parts, axis=0)
        SQ = np.concatenate(side_parts, axis=0) if side_parts else None
        return X, S, SQ
    return X
