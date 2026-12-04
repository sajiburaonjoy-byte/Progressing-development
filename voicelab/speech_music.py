"""Speech-over-music robustness for stage 1 (style/tone/expression must be heard THROUGH background music).

Idea: the model's input is speech + music, its target is the CLEAN speech (same neutral, envelope-normalised log-mel
as before). So the units/latents have to ignore the music and keep pitch movement, energy, articulation and timing.
Speaker identity is still not a target (the per-recording spectral envelope is removed, speaker-ID embeddings are off).

Music sources: real clips in data/handler/music (+ any folder given), then procedural music as fallback.
Mixing is deterministic per file (seed = hash of the path), changes music and level every ~15 s with 0.5 s cross-fades,
speech-to-music ratio drawn from [snr_lo, snr_hi] dB (measured on the speech-active samples).
"""
import glob
import hashlib
import os
import numpy as np
from . import audio

SR = audio.SR


def _rms(x):
    return float(np.sqrt(np.mean(np.asarray(x, np.float64) ** 2) + 1e-12))


def speech_rms(y):
    act = np.abs(y) > 0.1 * max(np.abs(y).max(), 1e-9)          # same activity rule as preprocess.normalise
    return _rms(y[act]) if act.any() else _rms(y)


def music_files(dirs):
    out = []
    for d in ([dirs] if isinstance(dirs, str) else dirs or []):
        out += [p for p in sorted(glob.glob(os.path.join(d, "**", "*"), recursive=True))
                if p.lower().endswith((".flac", ".wav", ".mp3", ".m4a", ".ogg")) and not p.lower().endswith(".side.flac")]
    return out


def _music_piece(n, rng, files, cache, procedural_share=0.4):
    from .handler import synth
    if files and rng.random() > procedural_share:
        p = files[int(rng.integers(0, len(files)))]
        if p not in cache:
            from .preprocess import load_any
            cache[p] = load_any(p).astype(np.float32)
        return synth._fit(cache[p], n, rng)
    return synth.procedural("music", n, rng)


def music_bed(n, seed, files=(), snr_range=(3.0, 25.0), seg_s=15.0, xfade_s=0.5):
    """Music of length n (unscaled pieces, each with its own level target drawn from snr_range) -> (bed, snr list)."""
    rng = np.random.default_rng(seed); cache = {}
    seg = int(seg_s * SR); xf = int(xfade_s * SR)
    bed = np.zeros(n, np.float32); snrs = []; start = 0
    while start < n:
        L = min(seg + xf, n - start)
        piece = _music_piece(L, rng, list(files), cache)
        piece = piece / max(_rms(piece), 1e-9)                 # unit RMS; caller scales by the drawn SNR
        snr = float(rng.uniform(*snr_range)); snrs.append(snr)
        w = np.ones(L, np.float32)
        if start > 0:
            k = min(xf, L); w[:k] = np.linspace(0, 1, k, dtype=np.float32)
        if start + L < n:
            k = min(xf, L); w[-k:] = np.minimum(w[-k:], np.linspace(1, 0, k, dtype=np.float32))
        bed[start:start + L] += piece * w * 10 ** (-snr / 20)  # level relative to unit speech RMS
        start += seg
    return bed, snrs


def mix(y, seed, files=(), snr_range=(3.0, 25.0)):
    """speech y (float, 16 kHz) + music at the drawn speech-to-music ratios. Returns (mixed, mean SNR actually drawn)."""
    bed, snrs = music_bed(len(y), seed, files, snr_range)
    mixed = y + bed * speech_rms(y)
    return mixed.astype(np.float32), float(np.mean(snrs))


def path_seed(path):
    return int(hashlib.md5(os.path.abspath(path).encode()).hexdigest()[:8], 16)


def measured_snr(clean, mixed):
    """speech-to-music ratio (dB) over the speech-active samples, from the actual mixture."""
    d = mixed - clean
    act = np.abs(clean) > 0.1 * max(np.abs(clean).max(), 1e-9)
    return 20 * np.log10(_rms(clean[act]) / _rms(d[act]))


def situation(y, seed, music_files=(), effect_files=(), snr_range=(3.0, 25.0), music_share=0.6, effect_every_s=12.0):
    """speech + (sometimes) music + sound effects, i.e. a recording situation. Used AS IS (input and target are the same mixture),
    so the model learns the effects/music/room too. Effects: real clips from effect_files (procedural fallback), 1 per ~12 s on average,
    level -15..+6 dB relative to the speech, 20 ms fades. Deterministic per seed."""
    from .handler import synth
    rng = np.random.default_rng([int(seed), 77])
    n = len(y); out = np.asarray(y, np.float32).copy(); ref = speech_rms(y); cache = {}
    if rng.random() < music_share:
        bed, _ = music_bed(n, int(rng.integers(1 << 30)), music_files, snr_range)
        out += bed * ref
    efiles = list(effect_files)
    count = int(rng.poisson(max(n / SR / effect_every_s, 0.5)))
    for _ in range(count):
        if efiles and rng.random() < 0.8:
            pth = efiles[int(rng.integers(0, len(efiles)))]
            if pth not in cache:
                from .preprocess import load_any
                cache[pth] = load_any(pth).astype(np.float32)
            ev = cache[pth]
        else:
            ev = synth.procedural("effect", int(rng.uniform(0.25, 1.5) * SR), rng)
        ev = ev[: int(min(len(ev), 6 * SR))]
        if len(ev) < 64:
            continue
        k = min(int(0.02 * SR), len(ev) // 2); ev = ev.copy()
        ev[:k] *= np.linspace(0, 1, k, dtype=np.float32); ev[-k:] *= np.linspace(1, 0, k, dtype=np.float32)
        ev = ev / max(_rms(ev), 1e-9) * ref * 10 ** (rng.uniform(-15, 6) / 20)
        a = int(rng.integers(0, max(1, n - len(ev)))); b = min(n, a + len(ev))
        out[a:b] += ev[: b - a]
    return out.astype(np.float32)
