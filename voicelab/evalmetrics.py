"""Objective checks for voice cloning, so success is a number as well as a listening impression.

Everything here is computed from audio only (no transcripts):
  identity   is the output closer to the reference voice or to the source (unseen) speaker? (long-term spectral envelope)
  gender     a probe trained on the reference voices' envelopes: does the output read as the reference voice's gender?
  melody     F0 contour correlation with the unseen speaker (tone transferred)
  rhythm     loudness-envelope correlation with the unseen speaker (timing/expression transferred)
  hygiene    music-like frames left in a sample, voiced share"""
import glob
import json
import os
import re
import numpy as np
from scipy.signal import hilbert, butter, sosfilt
from scipy.ndimage import uniform_filter1d

from . import audio, pitch, vocoder, musicguard

_BAND = butter(4, [100, 4000], "bandpass", fs=audio.SR, output="sos")


def envelope_vector(y, coefs=14):
    """Long-term vocal-tract envelope: mean log-mel of the active frames, cepstrally smoothed, level removed."""
    lm = audio.log_mel(y)
    lvl = lm.mean(1)
    act = lvl > np.percentile(lvl, 35)
    e = lm[act].mean(0) if act.any() else lm.mean(0)
    e = vocoder.smooth_envelope(e[None], coefs)[0]
    return e - e.mean()


def window_vectors(y, seconds=4.0):
    n = int(seconds * audio.SR)
    return np.array([envelope_vector(y[i:i + n]) for i in range(0, max(1, len(y) - n + 1), n)]) if len(y) >= n else np.array([envelope_vector(y)])


class GenderProbe:
    """Tiny logistic regression on envelope vectors (pitch is NOT used, so it cannot cheat with F0)."""

    def fit(self, X, y, steps=400, lr=0.3):
        self.mu, self.sd = X.mean(0), X.std(0) + 1e-6
        Z = (X - self.mu) / self.sd
        self.w, self.b = np.zeros(Z.shape[1]), 0.0
        for _ in range(steps):
            p = 1 / (1 + np.exp(-(Z @ self.w + self.b)))
            g = p - y
            self.w -= lr * (Z.T @ g / len(y) + 0.01 * self.w)
            self.b -= lr * g.mean()
        return self

    def prob_female(self, X):
        return 1 / (1 + np.exp(-(((X - self.mu) / self.sd) @ self.w + self.b)))


def _corr(a, b):
    n = min(len(a), len(b))
    a, b = np.asarray(a[:n], float), np.asarray(b[:n], float)
    m = ~np.isnan(a) & ~np.isnan(b)
    return float(np.corrcoef(a[m], b[m])[0, 1]) if m.sum() > 20 and a[m].std() > 0 and b[m].std() > 0 else None


def _semitones(y):
    t, f, _ = pitch.track_f0(y, step=0.016)
    v = f > 0
    s = np.full(len(f), np.nan)
    if v.sum() > 5:
        s[v] = 12 * np.log2(f[v] / np.median(f[v]))
    return s


def _loudness(y):
    e = np.abs(hilbert(sosfilt(_BAND, y)))
    return np.log(uniform_filter1d(e, 400)[::160] + 1e-4)


def evaluate_samples(sample_dir, reference_paths, genders, out_path=None):
    """reference_paths {label: wav of the reference clip}; genders {label: 'f'|'m'}. Reads the files written by stage1.samples."""
    refs = {k: audio.read_wav(p) for k, p in reference_paths.items()}
    ref_vec = {k: window_vectors(y) for k, y in refs.items()}
    X = np.concatenate([ref_vec[k] for k in refs]); Y = np.concatenate([np.full(len(ref_vec[k]), 1.0 if genders.get(k) == "f" else 0.0) for k in refs])
    probe = GenderProbe().fit(X, Y) if len(set(Y)) == 2 else None
    names = sorted(glob.glob(os.path.join(sample_dir, "*.wav")))
    pat = re.compile(r"^(?P<win>[a-z]+W\d+)_(?P<spk>.+?)_(?:R-(?P<ref>.+?)_(?P<kind>\d\d)_.*|00_.*)\.wav$")
    src = {}; outs = {}
    for p in names:
        m = pat.match(os.path.basename(p))
        if not m:
            continue
        y = audio.read_wav(p)
        if m.group("ref") is None:
            src[m.group("win")] = y
        else:
            outs.setdefault((m.group("ref"), m.group("kind")), []).append((m.group("win"), y))
    src_vec = np.mean([envelope_vector(y) for y in src.values()], axis=0) if src else None
    report = {"windows": len(src), "per_reference_and_file_type": {}}
    for (ref, kind), items in sorted(outs.items()):
        if ref not in refs:
            continue
        ref_env = np.mean(ref_vec[ref], axis=0)
        vec = np.mean([envelope_vector(y) for _, y in items], axis=0)
        d_ref, d_src = float(np.abs(vec - ref_env).mean()), (float(np.abs(vec - src_vec).mean()) if src_vec is not None else None)
        mel = [_corr(_semitones(y), _semitones(src[w])) for w, y in items if w in src]
        rhy = [_corr(_loudness(y), _loudness(src[w])) for w, y in items if w in src]
        music = [float(musicguard.music_frame_mask(y).mean()) for _, y in items]
        entry = {"envelope_distance_to_reference": d_ref, "envelope_distance_to_source": d_src,
                 "closer_to_reference_than_source": bool(d_src is None or d_ref < d_src),
                 "melody_correlation_with_source": float(np.mean([c for c in mel if c is not None])) if any(c is not None for c in mel) else None,
                 "loudness_correlation_with_source": float(np.mean([c for c in rhy if c is not None])) if any(c is not None for c in rhy) else None,
                 "music_like_share": float(np.mean(music))}
        if probe is not None:
            pf = float(np.mean(probe.prob_female(np.array([envelope_vector(y) for _, y in items]))))
            entry["probe_female_probability"] = pf
            entry["reads_as_reference_gender"] = bool((pf > 0.5) == (genders.get(ref) == "f"))
        report["per_reference_and_file_type"][f"{ref}/{kind}"] = entry
    if probe is not None:
        report["gender_probe_on_reference_clips"] = {"trained_on": sorted(refs), "note": "envelope only, no pitch"}
        if src:
            report["gender_probe_unseen_source_female_probability"] = float(np.mean(probe.prob_female(np.array([envelope_vector(y) for y in src.values()]))))
    if out_path:
        json.dump(report, open(out_path, "w"), indent=2)
    return report
