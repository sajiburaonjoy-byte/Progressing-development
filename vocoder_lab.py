"""Where does intelligibility get lost in mel -> waveform?  Same recording, several reconstructions."""
import sys, os
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from voicelab import audio, master, profile

def f0_frames(y, n):
    t, f0, _ = profile.yin(y)
    v = f0 > 0
    tf = np.arange(n) * audio.HOP / audio.SR
    if v.sum() < 5: return np.zeros(n)
    out = np.interp(tf, t[v], f0[v])
    near = np.array([np.abs(t[v] - x).min() < 0.025 for x in tf])          # voiced only if a YIN voiced frame is near
    return np.where(near, out, 0.0)

def pulse_phase(f0f, length):
    """Phase of a glottal-pulse train at f0 (noise where unvoiced): a coherent starting phase for Griffin-Lim."""
    n = length
    tf = np.arange(len(f0f)) * audio.HOP
    f0s = np.interp(np.arange(n), tf, f0f); v = (np.interp(np.arange(n), tf, (f0f > 0).astype(float)) > 0.5)
    ph = np.cumsum(np.where(v, f0s, 0) / audio.SR)
    pulses = np.zeros(n); idx = np.where(np.diff(np.floor(ph)) > 0)[0]; pulses[idx] = 1.0
    rng = np.random.default_rng(0)
    e = np.where(v, pulses * 8, rng.normal(0, 0.3, n))
    return np.angle(audio.stft(e)[:len(f0f)])

def comb(mag, f0f, beta=1.6):
    f = np.fft.rfftfreq(audio.N_FFT, 1 / audio.SR); w = np.clip((5000 - f) / 2000, 0, 1)
    out = mag.copy()
    for t, f0 in enumerate(f0f):
        if f0 > 60:
            C = np.exp(beta * np.cos(2 * np.pi * f / f0)) / np.i0(beta)
            out[t] *= 1 + w * (C - 1)
    return out

def lsd(y_ref, y, lo=0, hi=4000):
    A, B = np.abs(audio.stft(y_ref)), np.abs(audio.stft(y)); n = min(len(A), len(B)); A, B = A[:n], B[:n]
    f = np.fft.rfftfreq(audio.N_FFT, 1 / audio.SR); m = (f >= lo) & (f < hi); sp = A.mean(1) > np.percentile(A.mean(1), 40)
    return float(np.abs(20 * np.log10(A[sp][:, m] + 1e-4) - 20 * np.log10(B[sp][:, m] + 1e-4)).mean())

def variants(y):
    X = audio.stft(y); mag, ph = np.abs(X), np.angle(X); lm = audio.log_mel(y); n = len(lm); L = audio.HOP * (n - 1)
    mm = audio.mel_to_mag(lm); f0f = f0_frames(y, n)
    out = {"A_original": y[:L]}
    out["B_current_griffinlim_from_mel"] = audio.griffin_lim(lm, 60)
    out["C_fgla_from_TRUE_magnitude"] = audio.fgla(mag, None, 100)
    out["D_original_phase_plus_mel_magnitude"] = audio.istft(mm * np.exp(1j * ph), L)
    out["E_comb_harmonics_pulse_phase_fgla"] = audio.fgla(comb(mm, f0f), pulse_phase(f0f, L), 100)
    return out

if __name__ == "__main__":
    for tag, path in (("voice013", sys.argv[1]), ("voice012", sys.argv[2])):
        y = audio.read_wav(path); v = variants(y)
        print(tag, "  (LSD = mean log-spectrum distance to the original in dB, 0-4 kHz, speech frames; lower = closer)")
        for k, w in v.items():
            print(f"   {k:42s} LSD {lsd(v['A_original'], w):5.1f} dB")
            z, _ = master.master(w, -18.0, -1.0)
            audio.wavfile.write(f"{sys.argv[3]}/{tag}_{k}.wav", audio.SR, (z * 32767).astype(np.int16))
