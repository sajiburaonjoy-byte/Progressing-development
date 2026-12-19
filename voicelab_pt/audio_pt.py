"""SpeechT5-compatible audio preprocessing + Per-Utterance CMVN.

Matches microsoft/speecht5_hifigan:
  SR=16000, n_fft=1024, win=1024, hop=256, n_mels=80, fmin=80, fmax=7600,
  Slaney mel scale & area normalization, amplitude |STFT|, log10(max(mel, 1e-10)).
"""
import numpy as np

SR = 16000
N_FFT = 1024
HOP = 256
WIN = 1024
N_MELS = 80
F_MIN = 80.0
F_MAX = 7600.0
MEL_SPACE = "speecht5_slaney_log10_amp_v1"


def _hz_to_mel_slaney(hz):
    hz = np.asarray(hz, dtype=np.float64)
    f_sp = 200.0 / 3.0
    mels = hz / f_sp
    min_log_hz = 1000.0
    min_log_mel = min_log_hz / f_sp
    logstep = np.log(6.4) / 27.0
    return np.where(hz >= min_log_hz, min_log_mel + np.log(np.maximum(hz, 1e-10) / min_log_hz) / logstep, mels)


def _mel_to_hz_slaney(mels):
    mels = np.asarray(mels, dtype=np.float64)
    f_sp = 200.0 / 3.0
    freqs = f_sp * mels
    min_log_hz = 1000.0
    min_log_mel = min_log_hz / f_sp
    logstep = np.log(6.4) / 27.0
    return np.where(mels >= min_log_mel, min_log_hz * np.exp(logstep * (mels - min_log_mel)), freqs)


def _slaney_mel_filterbank(sr=SR, n_fft=N_FFT, n_mels=N_MELS, fmin=F_MIN, fmax=F_MAX):
    n_freqs = n_fft // 2 + 1
    fft_freqs = np.linspace(0.0, sr / 2.0, n_freqs, dtype=np.float64)
    mel_pts = np.linspace(_hz_to_mel_slaney(fmin), _hz_to_mel_slaney(fmax), n_mels + 2)
    hz_pts = _mel_to_hz_slaney(mel_pts)

    fb = np.zeros((n_mels, n_freqs), dtype=np.float64)
    for i in range(n_mels):
        lower, center, upper = hz_pts[i], hz_pts[i + 1], hz_pts[i + 2]
        left = (fft_freqs - lower) / max(center - lower, 1e-10)
        right = (upper - fft_freqs) / max(upper - center, 1e-10)
        fb[i] = np.maximum(0.0, np.minimum(left, right))
        # Slaney area normalization
        enorm = 2.0 / max(upper - lower, 1e-10)
        fb[i] *= enorm
    return fb.astype(np.float32)


_MEL_FB = _slaney_mel_filterbank()


def wav_to_logmel(y: np.ndarray) -> np.ndarray:
    """16 kHz mono float waveform -> (frames, 80) SpeechT5-compatible amplitude log10-mel."""
    y = np.asarray(y, dtype=np.float32).reshape(-1)
    pad = WIN // 2
    y_pad = np.pad(y, (pad, pad), mode="reflect") if len(y) > pad else np.pad(y, (pad, pad))
    if len(y_pad) < WIN:
        y_pad = np.pad(y_pad, (0, WIN - len(y_pad)))
    window = np.hanning(WIN).astype(np.float32)
    n_frames = 1 + (len(y_pad) - WIN) // HOP
    frames = np.empty((n_frames, WIN), dtype=np.float32)
    for i in range(n_frames):
        s = i * HOP
        frames[i] = y_pad[s:s + WIN] * window
    # Amplitude spectrogram (NOT squared power) to match SpeechT5HifiGan
    amp = np.abs(np.fft.rfft(frames, n=N_FFT, axis=1))
    mel = np.maximum(amp @ _MEL_FB.T, 1e-10)
    return np.log10(mel).astype(np.float32)


def cmvn(mel: np.ndarray, eps: float = 1e-4):
    """Per-utterance Cepstral Mean-Variance Normalization (float64 safe)."""
    m64 = np.asarray(mel, dtype=np.float64)
    mu = m64.mean(axis=0, keepdims=True)
    sd = np.maximum(m64.std(axis=0, keepdims=True), eps)
    norm = (m64 - mu) / sd
    return norm.astype(np.float32), mu.astype(np.float32), sd.astype(np.float32)


def extract_features(y: np.ndarray):
    """Returns (raw_log10_mel, cmvn_mel, mean, std)."""
    raw = wav_to_logmel(y)
    norm, mu, sd = cmvn(raw)
    return raw, norm, mu, sd
