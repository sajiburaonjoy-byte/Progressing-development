"""Recording clean-up for TTS training data (conservative on purpose).

  python -m voicelab.preprocess IN.m4a OUT.wav [--strength 1.0]

Steps: decode (ffmpeg) -> 16 kHz mono -> gentle high-pass -> stationary spectral-subtraction
denoise (noise profile from the quietest frames) -> level normalisation.
Over-denoising leaves artefacts that a TTS model then LEARNS, so the default is mild.
"""
import argparse
import subprocess
import tempfile
import numpy as np
from scipy.ndimage import uniform_filter1d
from scipy.signal import butter, sosfiltfilt
from scipy.ndimage import uniform_filter
from . import audio


def load_any(path):
    with tempfile.NamedTemporaryFile(suffix=".wav") as f:
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", path, "-ac", "1", "-ar", str(audio.SR), f.name], check=True)
        return audio.read_wav(f.name)


def highpass(y, hz=60.0):
    return sosfiltfilt(butter(4, hz, "highpass", fs=audio.SR, output="sos"), y)


def _smooth_vad(db, noise_db, margin=4.0, span=8.0, release=5, look=1):
    """Per-frame speech likelihood in [0,1]: frame level vs the noise floor, a 1-frame look-ahead/behind so
    onsets survive, and a short release so word tails fade instead of being chopped."""
    s = np.clip((db - noise_db - margin) / span, 0.0, 1.0)
    pad = np.pad(s, look, mode="edge")
    s = np.max([pad[k:k + len(s)] for k in range(2 * look + 1)], axis=0)
    out = np.zeros_like(s)
    for i in range(len(s)):
        prev = out[i - 1] if i else s[0]
        out[i] = s[i] if s[i] > prev else prev + (s[i] - prev) / release
    return out


def denoise(y, strength=1.0, noise_pct=12, speech_floor_db=-10.0, pause_floor_db=-22.0,
            lf_hz=400.0, lf_boost=1.6):
    """Stationary spectral subtraction, with (a) stronger subtraction in the low band where this
    recording's rumble lives and (b) deeper, smoothly gated attenuation inside pauses only."""
    S = audio.stft(y)
    mag = np.abs(S)
    f = np.fft.rfftfreq(audio.N_FFT, 1.0 / audio.SR)
    e = mag.mean(1)
    valid = e > 1e-6                                           # ignore digitally-empty frames (decoder padding)
    quiet = valid & (e <= np.percentile(e[valid], noise_pct))
    mu = mag[quiet].mean(0)                                    # stationary noise magnitude per bin
    alpha = 1.5 * strength * (1.0 + (lf_boost - 1.0) / (1.0 + np.exp((f - lf_hz) / 60.0)))   # smooth LF boost
    raw_gain = 1.0 - alpha[None, :] * mu[None, :] / np.maximum(mag, 1e-8)
    db = 20 * np.log10(e + 1e-9)
    s = _smooth_vad(db, float(np.median(db[quiet])))
    floor_db = pause_floor_db + (speech_floor_db - pause_floor_db) * s          # dB, per frame
    gain = np.maximum(raw_gain, (10 ** (floor_db / 20.0))[:, None])
    gain = uniform_filter(gain, size=(3, 3))                   # smooth -> fewer 'musical noise' blips
    return audio.istft(S * gain, len(y))


def normalise(y, target_rms_db=-23.0, peak=0.95):
    act = np.abs(y) > 0.1 * np.abs(y).max()
    g = 10 ** (target_rms_db / 20) / (np.sqrt((y[act] ** 2).mean()) + 1e-9)
    y = y * g
    return y * min(1.0, peak / np.abs(y).max())


def clean(y, strength=1.0):
    return normalise(denoise(highpass(y), strength))


def dereverb(y, rt60=0.6, strength=1.0, gmin=0.15, delay_ms=64, fsmooth=1):
    """Late-reverberation suppression (exponential decay model, spectral subtraction): the power that the room tail of the frames
    delay_ms earlier is expected to add is removed from every frame; direct sound and early reflections stay. Partial by design:
    gain never drops below gmin, strength 0 = off."""
    if strength <= 0:
        return y
    S = audio.stft(y); P = np.abs(S) ** 2; D = max(1, int(round(delay_ms / 1000 * audio.SR / audio.HOP)))
    Ps = uniform_filter1d(P, 3, axis=0)
    decay = np.exp(-2 * 6.908 / rt60 * D * audio.HOP / audio.SR)
    late = np.zeros_like(P); late[D:] = decay * Ps[:-D]
    G2 = np.maximum(1 - strength * late / (P + 1e-12), gmin ** 2)
    G = uniform_filter1d(np.sqrt(G2), 3, axis=0)
    if fsmooth > 1:
        G = uniform_filter1d(G, fsmooth, axis=1)           # smoother gain over frequency: fewer watery artifacts
    return audio.istft(S * G, len(y))


def level_stats(y):
    """(noise floor dB, speech level dB) of a recording: 10th / 90th percentile of the frame level. snr = speech - noise."""
    e = np.abs(audio.stft(y)).mean(1)
    db = 20 * np.log10(e[e > 1e-6] + 1e-9)
    return float(np.percentile(db, 10)), float(np.percentile(db, 90))


def auto_strength(y):
    """Denoise only as much as this recording needs: 0 for a clean one, up to 0.5 for a noisy one (SNR = speech - noise floor,
    in dB: >= 30 dB leave alone, <= 18 dB full). Measured on synthetic speech, strength 1.0 costs more speech than it removes noise."""
    lo, hi = level_stats(y)
    return float(np.clip((30.0 - (hi - lo)) / 12.0, 0.0, 1.0)) * 0.5


def denoise_long(y, strength=1.0, piece=600 * audio.SR, auto=True):
    """highpass + denoise with ONE noise profile per 10-minute piece. strength scales the automatic choice (auto=True)
    or is used as is (auto=False). Returns the cleaned signal and the strengths used per piece."""
    y = highpass(y)
    outs, used = [], []
    for i in range(0, len(y), piece):
        part = y[i:i + piece]
        st = (strength * auto_strength(part) if auto else strength) if strength > 0 else 0.0
        used.append(round(st, 2))
        outs.append(denoise(part, st) if st > 0.02 else part)
    return np.concatenate(outs), used


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("inp"); ap.add_argument("out"); ap.add_argument("--strength", type=float, default=1.0)
    a = ap.parse_args()
    audio.write_wav(a.out, clean(load_any(a.inp), a.strength))
