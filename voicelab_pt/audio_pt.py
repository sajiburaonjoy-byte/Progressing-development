"""Audio preprocessing with Per-Utterance CMVN to remove microphone/domain mismatch."""
import numpy as np

SR = 16000
N_FFT = 1024
HOP = 256
WIN = 1024
N_MELS = 80


def _mel_filterbank(sr=SR, n_fft=N_FFT, n_mels=N_MELS, fmin=40.0, fmax=7600.0):
    def hz_to_mel(hz):
        return 2595.0 * np.log10(1.0 + hz / 700.0)

    def mel_to_hz(mel):
        return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)

    mels = np.linspace(hz_to_mel(fmin), hz_to_mel(fmax), n_mels + 2)
    hz = mel_to_hz(mels)
    bins = np.floor((n_fft + 1) * hz / sr).astype(int)
    fb = np.zeros((n_mels, n_fft // 2 + 1), dtype=np.float32)
    for m in range(1, n_mels + 1):
        left, center, right = bins[m - 1], bins[m], bins[m + 1]
        if center > left:
            fb[m - 1, left:center] = (np.arange(left, center) - left) / (center - left)
        if right > center:
            fb[m - 1, center:right] = (right - np.arange(center, right)) / (right - center)
    return fb


_MEL_FB = _mel_filterbank()


def wav_to_logmel(y: np.ndarray) -> np.ndarray:
    """Convert 16 kHz mono float waveform -> (frames, n_mels) log-mel spectrogram."""
    y = np.asarray(y, dtype=np.float32).reshape(-1)
    if len(y) < WIN:
        y = np.pad(y, (0, WIN - len(y)))
    window = np.hanning(WIN).astype(np.float32)
    n_frames = 1 + (len(y) - WIN) // HOP
    frames = np.empty((n_frames, WIN), dtype=np.float32)
    for i in range(n_frames):
        s = i * HOP
        frames[i] = y[s:s + WIN] * window
    spec = np.abs(np.fft.rfft(frames, n=N_FFT, axis=1)) ** 2
    mel = np.maximum(spec @ _MEL_FB.T, 1e-8)
    return np.log(mel).astype(np.float32)


def cmvn(mel: np.ndarray, eps: float = 1e-4):
    """Per-utterance Cepstral Mean-Variance Normalization (float64 safe)."""
    m64 = np.asarray(mel, dtype=np.float64)
    mu = m64.mean(axis=0, keepdims=True)
    sd = np.maximum(m64.std(axis=0, keepdims=True), eps)
    norm = (m64 - mu) / sd
    return norm.astype(np.float32), mu.astype(np.float32), sd.astype(np.float32)


def extract_features(y: np.ndarray):
    """Returns (raw_logmel, cmvn_logmel, mean, std) for Stage-1 disentanglement."""
    raw = wav_to_logmel(y)
    norm, mu, sd = cmvn(raw)
    return raw, norm, mu, sd
