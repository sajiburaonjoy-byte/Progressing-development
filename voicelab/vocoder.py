"""Source-filter harmonic + noise vocoder (NumPy only). Replaces Griffin-Lim.

Phase is never estimated iteratively. Voiced sound is a sum of harmonics whose phase is the running
integral of the F0 contour, so every harmonic stays phase-locked from frame to frame (no flutter or jitter).
Unvoiced sound is shaped noise. The spectral envelope comes from a log-mel; the pitch comes from an explicit
F0 contour (a reference voice, a transferred sargam-relative contour, or a prosody-memory contour).
"""
import numpy as np
from scipy.ndimage import gaussian_filter1d

from . import audio
from .pitch import track_f0, fill_unvoiced

FRAME_STEP = audio.HOP / audio.SR
_AMP_SCALE = 2.0 / float(np.sum(audio.WIN))
_NOISE_MAG = float(np.sqrt(np.sum(audio.WIN ** 2)))


def frame_prosody(y, n_frames=None, fmin=65.0, fmax=500.0):
    """F0 (Hz, 0 = unvoiced) and soft voicing in [0,1] on the STFT frame grid (one value per 16 ms hop)."""
    t, f0, strength = track_f0(y, audio.SR, step=FRAME_STEP, fmin=fmin, fmax=fmax)
    n = n_frames if n_frames is not None else len(t)
    if len(f0) < n:
        f0 = np.pad(f0, (0, n - len(f0)))
        strength = np.pad(strength, (0, n - len(strength)))
    f0, strength = f0[:n], strength[:n]
    voicing = np.where(f0 > 0, np.clip((strength - 0.3) / 0.5, 0.35, 1.0), 0.0)
    return f0, voicing


def semitone_contour(f0, tonic_hz=None):
    """Continuous semitone distance from a tonic (Sa); NaN where unvoiced. Never snapped to a scale."""
    f0 = np.asarray(f0, np.float64)
    v = f0 > 0
    tonic = float(np.median(f0[v])) if tonic_hz is None else float(tonic_hz)
    st = np.full(len(f0), np.nan)
    st[v] = 12.0 * np.log2(f0[v] / tonic)
    return st, tonic


def contour_to_f0(semitones, base_hz, gain=1.0, floor=65.0, ceil=500.0):
    st = np.asarray(semitones, np.float64)
    f0 = np.where(np.isnan(st), 0.0, base_hz * 2.0 ** (gain * np.nan_to_num(st) / 12.0))
    return np.where(f0 > 0, np.clip(f0, floor, ceil), 0.0)


def _frame_amplitudes(mag, f0, fmax):
    n, nb = mag.shape
    hmax = int(fmax / max(40.0, float(np.min(f0)))) + 1
    h = np.arange(1, hmax + 1)[None, :]
    freq = f0[:, None] * h
    pos = freq / (audio.SR / audio.N_FFT)
    amp = np.empty_like(freq)
    lo = np.clip(np.floor(pos).astype(int), 0, nb - 2)
    frac = np.clip(pos - lo, 0.0, 1.0)
    rows = np.arange(n)[:, None]
    amp = mag[rows, lo] * (1 - frac) + mag[rows, lo + 1] * frac
    amp = np.where(freq < fmax, amp, 0.0)
    return amp * _AMP_SCALE, h[0]


def _harmonic_part(mag, f0, voicing, fmax):
    n = mag.shape[0]
    length = audio.HOP * (n - 1)
    t_frames = np.arange(n) * audio.HOP
    t_samples = np.arange(length)
    f0_s = np.interp(t_samples, t_frames, f0)
    phase = 2.0 * np.pi * np.cumsum(f0_s) / audio.SR
    amp, harmonics = _frame_amplitudes(mag, f0, fmax)
    amp = amp * voicing[:, None]
    out = np.zeros(length)
    ramp = (np.arange(audio.HOP) / audio.HOP)[None, :]
    for k in range(n - 1):
        a, b = k * audio.HOP, (k + 1) * audio.HOP
        seg = amp[k][:, None] + (amp[k + 1] - amp[k])[:, None] * ramp
        out[a:b] = np.sum(seg * np.cos(np.outer(harmonics, phase[a:b])), axis=0)
    return out


def _noise_part(mag, voicing, seed):
    n = mag.shape[0]
    length = audio.HOP * (n - 1)
    rng = np.random.default_rng(seed)
    white = rng.standard_normal(length + audio.N_FFT)
    S = audio.stft(white)[:n]
    freqs = np.fft.rfftfreq(audio.N_FFT, 1.0 / audio.SR)
    breath = np.where(freqs > 3000.0, 0.25, 0.0)[None, :]
    weight = (1.0 - voicing)[:, None] + voicing[:, None] * breath
    S = S / _NOISE_MAG * mag * weight
    return audio.istft(S, length)


def _shape_correction(x, target_logmel, keep=10, limit=2.0):
    """Match the rendered signal's smooth spectral envelope to the target mel (one non-iterative pass).

    The correction curve is cepstrally smoothed along frequency and clipped, so it can only change the broad
    envelope: harmonic peaks (the requested pitch) are untouched, and the STFT phase is the source's own."""
    n_mels = target_logmel.shape[1]
    S = audio.stft(x)
    m = min(len(S), len(target_logmel))
    cur = np.log(np.maximum(np.abs(S[:m]) @ audio.mel_bank(n_mels)[0].T, 1e-5))
    gain = np.clip(smooth_envelope(target_logmel[:m] - cur, keep), -limit, limit)
    gain = gaussian_filter1d(gain, 1.0, axis=0, mode="nearest")
    hz = audio._m2h(np.linspace(audio._h2m(audio.FMIN), audio._h2m(audio.FMAX), n_mels + 2))[1:-1]
    bins = np.fft.rfftfreq(audio.N_FFT, 1.0 / audio.SR)
    g = np.stack([np.interp(bins, hz, gain[i]) for i in range(m)])
    return audio.istft(S[:m] * np.exp(g), audio.HOP * (m - 1))


def smooth_envelope(logmel, keep=16):
    """Cepstral liftering along frequency: keeps the vocal-tract envelope, removes the source's harmonic ripple
    so the old pitch cannot leak into a render that uses a different F0."""
    from scipy.fft import dct, idct
    x = np.asarray(logmel, np.float64)
    c = dct(x, type=2, norm="ortho", axis=1)
    c[:, int(keep):] = 0.0
    return idct(c, type=2, norm="ortho", axis=1)


def render(logmel, f0, voicing=None, seed=0, passes=2, fmax=None, envelope_coeffs=24):
    """log-mel (frames x n_mels, natural log) + F0 contour (Hz per frame, 0 = unvoiced) -> waveform at 16 kHz.

    envelope_coeffs: cepstral smoothing of the mel (source-filter separation); None keeps the mel exactly as given.

    Returns a waveform of length HOP * (frames - 1), the same length Griffin-Lim used to return."""
    logmel = np.asarray(logmel, np.float64)
    if envelope_coeffs:
        logmel = smooth_envelope(logmel, envelope_coeffs)
    n = len(logmel)
    f0 = np.asarray(f0, np.float64)[:n]
    if len(f0) < n:
        f0 = np.pad(f0, (0, n - len(f0)))
    if voicing is None:
        voicing = (f0 > 0).astype(np.float64)
    voicing = np.asarray(voicing, np.float64)[:n]
    if len(voicing) < n:
        voicing = np.pad(voicing, (0, n - len(voicing)))
    voicing = gaussian_filter1d(np.where(f0 > 0, voicing, 0.0), 0.8, mode="nearest") * (f0 > 0)
    fmax = float(fmax or audio.FMAX)
    mag = audio.mel_to_mag(logmel)
    filled = fill_unvoiced(f0)
    x = _harmonic_part(mag, filled, voicing, fmax) + _noise_part(mag, voicing, seed)
    for _ in range(max(0, passes)):
        x = _shape_correction(x, logmel)
    return x


def voicing_from_mel(logmel):
    """Rough voicing in [0,1] from a log-mel alone: low-band dominance above the silence floor."""
    lm = np.asarray(logmel, np.float64)
    n_mels = lm.shape[1]
    hz = audio._m2h(np.linspace(audio._h2m(audio.FMIN), audio._h2m(audio.FMAX), n_mels + 2))[1:-1]
    e = np.exp(lm)
    low = e[:, hz < 1000.0].sum(1)
    tot = e.sum(1) + 1e-9
    level = np.log(tot)
    floor = np.percentile(level, 15)
    active = (level > floor + 0.8).astype(np.float64)
    ratio = np.clip((low / tot - 0.45) / 0.35, 0.0, 1.0)
    return gaussian_filter1d(active * ratio, 1.0, mode="nearest")


def stretch_prosody(f0, voicing, n_frames):
    """Time-stretch an F0/voicing track to n_frames (voiced/unvoiced decided on the stretched voicing)."""
    f0 = np.asarray(f0, np.float64)
    voicing = np.asarray(voicing, np.float64)
    src = np.linspace(0.0, 1.0, len(f0))
    dst = np.linspace(0.0, 1.0, n_frames)
    filled = fill_unvoiced(f0)
    f_out = np.exp(np.interp(dst, src, np.log(filled)))
    v_out = np.interp(dst, src, voicing)
    f_out = np.where(v_out > 0.3, f_out, 0.0)
    return f_out, v_out


def contour_from_unit_prosody(frame_ids, unit_semitones, unit_voiced, base_hz, gain=0.9, smooth=2.0):
    """Per-frame F0/voicing for a generated unit sequence from tonic-relative unit prototypes (prosody memory).

    unit_semitones[k] is the mean semitone distance of unit k from its speaker's tonic; the contour stays continuous."""
    frame_ids = np.asarray(frame_ids, int)
    st = np.asarray(unit_semitones, np.float64)[frame_ids]
    vo = np.asarray(unit_voiced, np.float64)[frame_ids]
    st = gaussian_filter1d(st, smooth, mode="nearest")
    vo = gaussian_filter1d(vo, smooth * 0.5, mode="nearest")
    f0 = base_hz * 2.0 ** (gain * st / 12.0)
    f0 = np.clip(f0, 65.0, 500.0)
    return np.where(vo > 0.5, f0, 0.0), np.clip(vo, 0.0, 1.0)
