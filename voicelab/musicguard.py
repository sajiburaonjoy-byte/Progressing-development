"""Music-bleed detector for 'clean speech' recordings (NumPy only, no trained classifier).

Speech harmonics glide; music notes, chords and drones keep fixed spectral peaks for more than half a second, and music
also leaves tonal energy in the speaker's pauses. Both are measured per window. Windows that look like speech + music are
flagged so they can be left out of training, of reference clips and of listening samples, whatever the folder is called."""
import numpy as np
from scipy.ndimage import uniform_filter1d, median_filter

from . import audio

WINDOW_S = 2.0
HOLD_FRAMES = 38


def tonal_sustain(y):
    """Per-frame count of spectral peaks (100 Hz - 4 kHz) that stay in place for about 0.6 s."""
    S = np.abs(audio.stft(np.asarray(y, np.float64))) + 1e-9
    lo, hi = int(100 / (audio.SR / audio.N_FFT)), int(4000 / (audio.SR / audio.N_FFT))
    L = np.log(S[:, lo:hi])
    local = median_filter(L, size=(1, 17), mode="nearest")
    peak = (L > np.roll(L, 1, 1)) & (L > np.roll(L, -1, 1)) & (L - local > 1.6)
    held = uniform_filter1d(peak.astype(np.float32), HOLD_FRAMES, axis=0, mode="nearest") > 0.85
    return held.sum(1).astype(np.float64), S


def pause_tonality(S, frame_energy, pct=15):
    """Peakiness of the spectrum in the quietest frames: a steady noise floor is flat, a music bleed is not."""
    quiet = frame_energy <= np.percentile(frame_energy, pct)
    if quiet.sum() < 5:
        return 0.0
    L = np.log(S[quiet][:, 6:260])
    return float(np.mean(L.max(1) - np.median(L, 1)))


def window_scores(y, window_s=WINDOW_S):
    """Returns per-window arrays (sustained tones, pause peakiness)."""
    sustain, S = tonal_sustain(y)
    energy = np.log(np.sum(S ** 2, 1))
    w = int(round(window_s * audio.SR / audio.HOP))
    n = max(1, len(sustain) // w)
    s = np.array([sustain[i * w:(i + 1) * w].mean() for i in range(n)])
    p = np.array([pause_tonality(S[i * w:(i + 1) * w], energy[i * w:(i + 1) * w]) for i in range(n)])
    return s, p
