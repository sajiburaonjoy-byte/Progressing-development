"""Compare CPU waveform reconstruction methods on a fixed reference recording.

Usage:
  python experiments/vocoder_benchmark.py INPUT.wav --out OUT_DIR

The benchmark is diagnostic: it does not modify training checkpoints or select a
production vocoder automatically. Oracle-phase output is an upper bound only.
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from voicelab import audio, master


def spectral_metrics(reference, candidate):
    n = min(len(reference), len(candidate))
    a = np.abs(audio.stft(reference[:n]))
    b = np.abs(audio.stft(candidate[:n]))
    frames = min(len(a), len(b))
    a, b = a[:frames], b[:frames]
    freq = np.fft.rfftfreq(audio.N_FFT, 1.0 / audio.SR)
    band = (freq >= 80) & (freq <= 7600)
    active = a.mean(axis=1) > np.percentile(a.mean(axis=1), 20)
    if not active.any():
        active = np.ones(len(a), dtype=bool)
    aa, bb = a[active][:, band], b[active][:, band]
    log_a = 20.0 * np.log10(aa + 1e-5)
    log_b = 20.0 * np.log10(bb + 1e-5)
    lsd = float(np.mean(np.abs(log_a - log_b)))
    convergence = float(np.linalg.norm(aa - bb) / max(np.linalg.norm(aa), 1e-9))
    return {"log_spectral_distance_db": lsd,
            "spectral_convergence": convergence,
            "compared_frames": int(frames)}


def reconstruct(y):
    lm64 = audio.log_mel(y, 64)
    lm128 = audio.log_mel(y, 128)
    lm256 = audio.log_mel(y, 256)
    n = len(lm64)
    length = audio.HOP * (n - 1)
    spectrum = audio.stft(y)[:n]
    magnitude = np.abs(spectrum)
    phase = np.angle(spectrum)
    outputs = {
        "griffinlim_mel64_60": audio.griffin_lim(lm64, 60),
        "fgla_mel64_100": audio.fgla(audio.mel_to_mag(lm64), None, 100, seed=0),
        "fgla_mel64_300": audio.fgla(audio.mel_to_mag(lm64), None, 300, seed=0),
        "fgla_mel128_100": audio.fgla(audio.mel_to_mag(lm128), None, 100, seed=0),
        "fgla_mel256_100": audio.fgla(audio.mel_to_mag(lm256), None, 100, seed=0),
        "oracle_phase_mel64": audio.istft(audio.mel_to_mag(lm64) * np.exp(1j * phase), length),
        "oracle_phase_true_magnitude": audio.istft(magnitude * np.exp(1j * phase), length),
    }
    return {k: np.asarray(v[:length], np.float64) for k, v in outputs.items()}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("input", help="16 kHz mono WAV reference")
    ap.add_argument("--out", required=True, help="output directory")
    ap.add_argument("--max-seconds", type=float, default=8.0)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    y = audio.read_wav(args.input)
    y = y[:int(args.max_seconds * audio.SR)]
    if len(y) < audio.N_FFT:
        raise SystemExit("Input is too short for the STFT benchmark")
    length = audio.HOP * (len(audio.log_mel(y)) - 1)
    y = y[:length]
    report = {
        "input": os.path.basename(args.input),
        "sample_rate": audio.SR,
        "duration_seconds": round(len(y) / audio.SR, 3),
        "metric_note": "Lower LSD and spectral convergence are closer to the reference. Oracle-phase variants use the reference phase and are not deployable inference methods.",
        "methods": {}
    }
    for name, candidate in reconstruct(y).items():
        report["methods"][name] = spectral_metrics(y, candidate)
        mastered, _ = master.master(candidate, -18.0, -1.0)
        audio.write_wav(os.path.join(args.out, name + ".wav"), mastered)
    report["ranking_by_lsd"] = sorted(
        report["methods"],
        key=lambda key: report["methods"][key]["log_spectral_distance_db"])
    with open(os.path.join(args.out, "benchmark.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
