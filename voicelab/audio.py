"""STFT / log-mel analysis and loudness-safe WAV helpers (NumPy only, CPU). Waveform synthesis lives in vocoder.py."""
import numpy as np
from scipy.io import wavfile
from scipy.ndimage import gaussian_filter1d

SR, N_FFT, HOP, N_MELS, FMIN, FMAX = 16000, 1024, 256, 64, 50.0, 7600.0
WIN = np.hanning(N_FFT + 1)[:-1]


def _h2m(f): return 2595.0 * np.log10(1 + f / 700.0)
def _m2h(m): return 700.0 * (10 ** (m / 2595.0) - 1)


def mel_filterbank(n_mels=None):
    n_mels = n_mels or N_MELS
    hz = _m2h(np.linspace(_h2m(FMIN), _h2m(FMAX), n_mels + 2))
    bins = np.fft.rfftfreq(N_FFT, 1.0 / SR)
    fb = np.zeros((n_mels, len(bins)))
    for i in range(n_mels):
        l, c, r = hz[i], hz[i + 1], hz[i + 2]
        fb[i] = np.maximum(0, np.minimum((bins - l) / (c - l), (r - bins) / (r - c)))
    return fb * (2.0 / (hz[2:] - hz[:-2]))[:, None]


_BANKS = {}


def mel_bank(n_mels=None):
    """(filterbank, pseudo-inverse) for any resolution; more bins = more harmonic detail survives."""
    n_mels = n_mels or N_MELS
    if n_mels not in _BANKS:
        fb = mel_filterbank(n_mels)
        _BANKS[n_mels] = (fb, np.linalg.pinv(fb))
    return _BANKS[n_mels]


FB, FB_PINV = mel_bank(N_MELS)


def stft(y):
    yp = np.pad(y, (N_FFT // 2, N_FFT // 2), mode="reflect")
    n = 1 + (len(yp) - N_FFT) // HOP
    idx = np.arange(N_FFT)[None, :] + HOP * np.arange(n)[:, None]
    return np.fft.rfft(yp[idx] * WIN, axis=1)


def istft(S, length):
    fr = np.fft.irfft(S, n=N_FFT, axis=1) * WIN
    n = fr.shape[0]
    out = np.zeros(HOP * (n - 1) + N_FFT)
    ws = np.zeros_like(out)
    for i in range(n):
        out[i * HOP:i * HOP + N_FFT] += fr[i]
        ws[i * HOP:i * HOP + N_FFT] += WIN ** 2
    out /= np.maximum(ws, 1e-8)
    return out[N_FFT // 2:N_FFT // 2 + length]


def log_mel(y, n_mels=None):
    """-> (frames, n_mels) natural-log mel magnitude (default resolution N_MELS)."""
    return np.log(np.maximum(np.abs(stft(y)) @ mel_bank(n_mels)[0].T, 1e-5))


def smooth_log_mel(logmel, sigma=0.55):
    """Light temporal smoothing to reduce frame-to-frame spectral flicker without heavy smearing."""
    x = np.asarray(logmel, np.float64)
    if sigma <= 0 or len(x) < 3:
        return x.copy()
    return gaussian_filter1d(x, sigma=float(sigma), axis=0, mode="nearest")


def read_wav(path):
    sr, y = wavfile.read(path)
    y = np.asarray(y)
    source_dtype = y.dtype
    if y.ndim > 1:
        y = y.astype(np.float64).mean(1)
    # Inspect the original PCM dtype BEFORE conversion; checking after astype(float)
    # silently skipped integer scaling and fed values around +/-32768 into the model.
    if np.issubdtype(source_dtype, np.integer):
        info = np.iinfo(source_dtype)
        if np.issubdtype(source_dtype, np.unsignedinteger):
            midpoint = (float(info.max) + 1.0) / 2.0
            y = (y.astype(np.float64) - midpoint) / midpoint
        else:
            y = y.astype(np.float64) / float(max(abs(info.min), info.max + 1))
    else:
        y = y.astype(np.float64)
    if sr != SR:
        raise ValueError(f"{path}: expected {SR} Hz, got {sr} (resample first)")
    return y


def write_wav(path, y):
    y = np.asarray(y)
    y = y / max(1e-9, np.abs(y).max()) * 0.9
    wavfile.write(path, SR, (y * 32767).astype(np.int16))


def mel_to_mag(logmel):
    """log-mel -> smooth linear magnitude (pseudo-inverse); resolution taken from logmel.shape[1]."""
    return np.maximum(np.exp(logmel) @ mel_bank(logmel.shape[1])[1].T, 0.0)
