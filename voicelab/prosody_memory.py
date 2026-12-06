"""Speaker-neutral prosody/acoustic descriptor memory for the pre-text stage.

Descriptors are derived from waveform frames, without transcripts or phoneme labels.
They preserve pitch, voicing, energy, spectral brightness, and harmonicity statistics
for later style-conditioned learning. They are not speaker identity embeddings.
"""
import json
import os
import numpy as np
from . import audio, preprocess

FEATURE_NAMES = ["f0_hz", "voicing_confidence", "frame_rms", "spectral_centroid_hz", "spectral_flatness", "pitch_delta_hz"]


def waveform_features(y):
    """Return frame-aligned features using the same STFT frame grid as log-mel."""
    y = np.asarray(y, np.float64).reshape(-1)
    if len(y) < audio.N_FFT:
        y = np.pad(y, (0, audio.N_FFT-len(y)))
    spec = audio.stft(y)
    mag = np.abs(spec) + 1e-9
    power = mag * mag
    ac = np.fft.irfft(power, n=audio.N_FFT, axis=1)
    ac0 = np.maximum(ac[:, 0], 1e-10)
    lo, hi = max(2, int(audio.SR/400)), min(audio.N_FFT//2, int(audio.SR/65))
    region = ac[:, lo:hi+1] / ac0[:, None]
    lag = np.argmax(region, axis=1) + lo
    confidence = np.max(region, axis=1)
    f0 = audio.SR / np.maximum(lag, 1)
    voiced = confidence >= 0.28
    f0 = np.where(voiced, f0, 0.0)
    freqs = np.fft.rfftfreq(audio.N_FFT, 1/audio.SR)
    den = np.maximum(mag.sum(1), 1e-9)
    centroid = (mag @ freqs) / den
    flatness = np.exp(np.log(mag).mean(1)) / np.maximum(mag.mean(1), 1e-9)
    rms = np.sqrt(np.maximum(power.sum(1) / audio.N_FFT, 1e-12))
    delta = np.zeros_like(f0)
    if len(f0) > 1:
        delta[1:] = np.diff(f0)
    return np.stack([f0, confidence, rms, centroid, flatness, delta], axis=1).astype(np.float32)


def _robust_profile(x):
    if len(x) == 0:
        return np.zeros((6, 4), np.float32)
    return np.stack([np.median(x, axis=0), np.percentile(x, 10, axis=0),
                     np.percentile(x, 90, axis=0), np.mean(x, axis=0)], axis=1).astype(np.float32)


def _speaker_profile_similarity(speaker_rows, names):
    """Return profile medians and a two-or-more-speaker-safe similarity matrix."""
    profiles = np.stack([speaker_rows[n][:, 0] for n in names]) if names else np.zeros((0, 6))
    center = np.mean(profiles, axis=0) if len(profiles) else np.zeros(6)
    within_spreads = np.stack([speaker_rows[n][:, 2] - speaker_rows[n][:, 1] for n in names]) if names else np.zeros((0, 6))
    scale = np.median(np.maximum(within_spreads, 1e-3), axis=0) + 1e-3 if len(within_spreads) else np.ones(6)
    if len(profiles):
        delta = (profiles[:, None, :] - profiles[None, :, :]) / scale[None, None, :]
        similarity = np.exp(-0.5 * np.mean(delta * delta, axis=2))
    else:
        similarity = np.zeros((0, 0))
    return profiles, center, scale, similarity


def build_prosody_memory(model, dataset, mean, std, out_dir, max_windows_per_speaker=120, seed=53):
    rng = np.random.default_rng(seed)
    step = int(model.cfg["stride"] * model.cfg.get("unit_stride", 1))
    K = int(model.cfg["K"])
    wave_cache = {}
    speaker_rows = {}
    speaker_tonic = {}
    token_sum = np.zeros((K, 6), np.float64)
    token_count = np.zeros(K, np.float64)
    st_sum = np.zeros(K, np.float64)
    st_count = np.zeros(K, np.float64)
    voiced_frac_sum = np.zeros(K, np.float64)
    for speaker in dataset.spk:
        files = [i for i, (name, _) in enumerate(dataset.files) if name == speaker]
        windows = dataset.win["train"]
        windows = windows[np.isin(windows[:, 0], files)] if len(windows) else windows
        if len(windows) > max_windows_per_speaker:
            windows = windows[rng.choice(len(windows), max_windows_per_speaker, replace=False)]
        feats_all = []
        for fi in files:
            if fi not in wave_cache:
                wave_cache[fi] = waveform_features(preprocess.load_any(dataset.files[fi][1]))
        voiced_f0 = np.concatenate([wave_cache[fi][wave_cache[fi][:, 1] >= 0.28, 0] for fi in files]) if files else np.zeros(0)
        voiced_f0 = voiced_f0[voiced_f0 > 0]
        tonic = float(np.median(voiced_f0)) if len(voiced_f0) else 0.0
        speaker_tonic[speaker] = tonic
        for fi, start in windows:
            fi, start = int(fi), int(start)
            feats = wave_cache[fi]
            x = dataset.get(fi, start, mean, std)
            ids = model.units(x[None])[::step]
            n = min(len(ids), len(x)//step, max(0, len(feats)-start//1))
            for j, token in enumerate(ids[:n]):
                a = start + j*step
                b = min(a+step, len(feats))
                if b <= a: continue
                f = feats[a:b].mean(0)
                token_sum[token] += f
                token_count[token] += 1
                feats_all.append(f)
                seg = feats[a:b]
                strict = (seg[:, 1] >= 0.45) & (seg[:, 0] > 0)
                voiced_frac_sum[token] += float(strict.mean())
                voiced_seg = seg[strict, 0]
                if tonic > 0 and len(voiced_seg):
                    st_sum[token] += float(np.clip(12.0 * np.log2(np.median(voiced_seg) / tonic), -12.0, 12.0))
                    st_count[token] += 1
        rows = np.asarray(feats_all, np.float32).reshape(-1, 6)
        voiced = rows[rows[:, 1] >= 0.28] if len(rows) else rows
        speaker_rows[speaker] = _robust_profile(voiced if len(voiced) else rows)
    nz = token_count > 0
    token_mean = np.zeros((K, 6), np.float32)
    token_mean[nz] = (token_sum[nz] / token_count[nz, None]).astype(np.float32)
    # Compare speaker medians using each feature's pooled within-speaker spread.
    # Z-scoring across speaker means is degenerate with only two speakers: after
    # centering, their vectors become exact opposites and cosine is always -1.
    names = list(dataset.spk)
    unit_semitones = np.zeros(K, np.float32)
    has_st = st_count > 0
    unit_semitones[has_st] = (st_sum[has_st] / st_count[has_st]).astype(np.float32)
    unit_voiced_ratio = np.zeros(K, np.float32)
    unit_voiced_ratio[nz] = (voiced_frac_sum[nz] / token_count[nz]).astype(np.float32)
    # A bounded RBF similarity remains meaningful with two speakers and does
    # not force every distinct pair to -1. It is descriptive, not identity.
    profiles, center, scale, similarity = _speaker_profile_similarity(speaker_rows, names)
    report = {
        "feature_names": FEATURE_NAMES,
        "speaker_names": names,
        "speaker_profile_columns": ["median", "p10", "p90", "mean"],
        "speaker_profiles": {n: speaker_rows[n].tolist() for n in names},
        "speaker_prosody_similarity": similarity.tolist(),
        "speaker_similarity_normalization": "RBF similarity of speaker median features scaled by pooled within-speaker p90-p10 spread; avoids degenerate two-speaker cosine",
        "unit_prosody_prototypes": token_mean.tolist(),
        "unit_observation_counts": token_count.astype(int).tolist(),
        "speaker_tonic_hz": {n: speaker_tonic.get(n, 0.0) for n in names},
        "unit_tonic_relative_semitones": unit_semitones.tolist(),
        "unit_voiced_ratio": unit_voiced_ratio.tolist(),
        "tonic_relative_note": "Each unit's pitch is measured in semitones from its own speaker's median F0 (Sa), so different speakers share one scale. Continuous values, never snapped to notes.",
        "unit_duration_ms": step * 16,
        "held_out_speakers_used": [],
        "interpretation": "Unlabelled prosody/acoustic statistics for future style conditioning; not phoneme labels or speaker identity embeddings."
    }
    os.makedirs(out_dir, exist_ok=True)
    np.savez_compressed(os.path.join(out_dir, "prosody_memory.npz"),
                        speaker_profiles=profiles.astype(np.float32),
                        speaker_similarity=similarity.astype(np.float32),
                        speaker_profile_center=center.astype(np.float32),
                        speaker_profile_scale=scale.astype(np.float32),
                        unit_prosody_prototypes=token_mean,
                        unit_observation_counts=token_count.astype(np.int64),
                        unit_tonic_relative_semitones=unit_semitones,
                        unit_voiced_ratio=unit_voiced_ratio,
                        speaker_tonic_hz=np.array([speaker_tonic.get(n, 0.0) for n in names], np.float32))
    with open(os.path.join(out_dir, "prosody_memory_report.json"), "w") as f:
        json.dump(report, f, indent=2)
    return report


def load_prosody_memory(path):
    """Load the saved tonic-relative unit pitch prototypes (or None if the file does not exist)."""
    if not os.path.exists(path):
        return None
    z = np.load(path)
    if "unit_tonic_relative_semitones" not in z.files:
        return None
    return {"semitones": z["unit_tonic_relative_semitones"], "voiced": z["unit_voiced_ratio"],
            "tonics": z["speaker_tonic_hz"]}
