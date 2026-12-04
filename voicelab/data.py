"""Dataset tooling: synthetic test voice, wav->mel preparation, deterministic batching.

Corpus layout (data dir):
  manifest.jsonl   {"id","text","wav","durs"?}
  mels/<id>.npy    log-mel (frames, 64)
  stats.npz        mel mean/std (frozen after first creation => stable across stages)
  align.json       {id: [frames per token]}  written by the aligner; overrides manifest durs
Token sequence = [<sil>] + characters + [<sil>]  (durs has one entry per token).
"""
import json
import os
import numpy as np
from . import audio, text


# --------------------------------------------------------------------------
# Synthetic "voice": each character has a fixed acoustic signature, so a
# text->audio mapping (and exact ground-truth timing) exists. Validation only.
# --------------------------------------------------------------------------
_LETTERS = [chr(c) for c in range(0x0985, 0x09A0)] + [chr(c) for c in range(0x09BE, 0x09C9)]


def _char_sig(ch):
    i = ord(ch)
    return 110.0 + (i * 13) % 90, 300.0 + (i * 37) % 600, 1000.0 + (i * 71) % 1600


NEUTRAL = dict(f0=1.0, formant=1.0, speed=1.0, gain=1.0, noise=0.003)


def _silence(n_frames, rng, noise=0.003):
    return rng.normal(0, noise, n_frames * audio.HOP)


def synth_char(ch, n_frames, rng, st=NEUTRAL):
    if ch == " " or ch in ",।":
        return _silence(n_frames, rng, st["noise"])
    n = n_frames * audio.HOP
    f0, F1, F2 = _char_sig(ch)
    f0, F1, F2 = f0 * st["f0"], F1 * st["formant"], F2 * st["formant"]
    t = np.arange(n) / audio.SR
    y = np.zeros(n)
    for h in range(1, 40):
        f = h * f0
        if f > 5000:
            break
        a = np.exp(-((f - F1) / 160.0) ** 2) + 0.6 * np.exp(-((f - F2) / 260.0) ** 2) + 0.02
        y += a * np.sin(2 * np.pi * f * t)
    fade = min(n // 4, 160)
    env = np.ones(n)
    env[:fade] = np.linspace(0, 1, fade)
    env[-fade:] = np.linspace(1, 0, fade)
    return 0.3 * st["gain"] * y * env / max(1e-9, np.abs(y).max()) + rng.normal(0, st["noise"], n)


def make_synthetic_corpus(out_dir, n_utts=240, seed=0, write_durs=False, style=None, style_name=None, prefix="u", append=False, speaker=None):
    """Ground-truth timing always goes to truth_durs.json; it enters the manifest only if write_durs."""
    os.makedirs(os.path.join(out_dir, "wavs"), exist_ok=True)
    rng = np.random.default_rng(seed)
    st = dict(NEUTRAL, **(style or {}))
    truth = {}
    with open(os.path.join(out_dir, "manifest.jsonl"), "a" if append else "w", encoding="utf-8") as f:
        for u in range(n_utts):
            words = ["".join(rng.choice(_LETTERS, rng.integers(2, 5))) for _ in range(rng.integers(2, 4))]
            s = " ".join(words) + ("।" if rng.random() < 0.5 else "")
            lead, trail = int(rng.integers(3, 10)), int(rng.integers(3, 10))
            durs, parts = [lead], [_silence(lead, rng, st["noise"])]
            for ch in s:
                d = int(rng.integers(4, 9)) if ch not in " ।" else int(rng.integers(3, 6))
                d = max(2, int(round(d * st["speed"])))
                durs.append(d)
                parts.append(synth_char(ch, d, rng, st))
            durs.append(trail)
            parts.append(_silence(trail, rng, st["noise"]))
            uid = f"{prefix}{u:04d}"
            path = os.path.join(out_dir, "wavs", uid + ".wav")
            audio.write_wav(path, np.concatenate(parts))
            row = {"id": uid, "text": s, "wav": path}
            if style_name:
                row["style"] = style_name
            if speaker:
                row["speaker"] = speaker
            if write_durs:
                row["durs"] = durs
            truth[uid] = durs
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    tp = os.path.join(out_dir, "truth_durs.json")
    old = json.load(open(tp)) if (append and os.path.exists(tp)) else {}
    old.update(truth)
    json.dump(old, open(tp, "w"))


# --------------------------------------------------------------------------
# Real-data preparation
# --------------------------------------------------------------------------
def rough_align(ids, mel):
    """Flat-start alignment: leading/trailing <sil> from an energy threshold, the voiced span split
    proportionally to per-token weights.  Only the starting point for the aligner."""
    F, n_tok = len(mel), len(ids)
    energy = np.exp(mel).mean(1)
    noise = np.median(energy[energy <= np.percentile(energy, 10)])       # noise floor of THIS recording
    voiced = np.where(energy > noise * 10 ** (10 / 20))[0]               # > 10 dB above it
    a, b = (voiced[0], voiced[-1] + 1) if len(voiced) else (1, F - 1)
    a, b = max(a, 1), min(b, F - 1)
    if b <= a:
        a, b = 1, F - 1
    mid = ids[1:-1]
    w = np.array([0.5 if text.VOCAB[i] in " ,।.?!" else 1.0 for i in mid])
    d = np.maximum(1, np.rint(w / w.sum() * (b - a))).astype(int)
    d[np.argmax(d)] += (b - a) - d.sum()
    return [a] + d.tolist() + [F - b]


def neutralize_mel(mel):
    """Remove a recording's stationary per-frequency envelope, retaining dynamic style.

    The removed envelope carries much of the speaker-specific vocal-tract/timbre
    signature. Frame-to-frame pitch, energy, articulation and timing remain.
    """
    x = np.asarray(mel, np.float32)
    if x.ndim != 2 or len(x) < 2:
        return x.copy()
    level = x.mean(1)
    lo, hi = np.percentile(level, [10, 95])
    active = level > lo + 0.25 * (hi - lo)
    if active.sum() < max(2, int(0.05 * len(x))):
        active = np.ones(len(x), dtype=bool)
    envelope = np.median(x[active], axis=0, keepdims=True)
    return (x - envelope).astype(np.float32)


def prepare(data_dir):
    mdir = os.path.join(data_dir, "mels")
    os.makedirs(mdir, exist_ok=True)
    rows = [json.loads(l) for l in open(os.path.join(data_dir, "manifest.jsonl"), encoding="utf-8")]
    sp = os.path.join(data_dir, "stats.npz")
    for r in rows:
        mp = os.path.join(mdir, r["id"] + ".npy")
        if not os.path.exists(mp):
            m = audio.log_mel(audio.read_wav(r["wav"]))
            np.save(mp, m.astype(np.float32))
    version = 2
    rebuild_stats = True
    if os.path.exists(sp):
        try:
            with np.load(sp) as old:
                rebuild_stats = int(old.get("normalization_version", 0)) != version
        except Exception:
            rebuild_stats = True
    if rebuild_stats:
        mm = [neutralize_mel(np.load(os.path.join(mdir, r["id"] + ".npy"))) for r in rows]
        cat = np.concatenate(mm)
        np.savez(sp, mean=cat.mean(0), std=cat.std(0) + 1e-3,
                 normalization_version=np.array(version, dtype=np.int32))
    return len(rows)


class Corpus:
    def __init__(self, data_dir):
        st = np.load(os.path.join(data_dir, "stats.npz"))
        self.mean, self.std = st["mean"].astype(np.float32), st["std"].astype(np.float32)
        ap = os.path.join(data_dir, "align.json")
        align = json.load(open(ap)) if os.path.exists(ap) else {}
        self.ids, self.items, self.skipped, self.spk = [], [], 0, []
        sp_path = os.path.join(data_dir, "speakers.json")           # append-only registry => stable speaker ids
        self.spk_names = json.load(open(sp_path, encoding="utf-8")) if os.path.exists(sp_path) else []
        for l in open(os.path.join(data_dir, "manifest.jsonl"), encoding="utf-8"):
            r = json.loads(l)
            tok = text.encode(r["text"])
            m = np.load(os.path.join(data_dir, "mels", r["id"] + ".npy"))
            durs = align.get(r["id"]) or r.get("durs")
            if durs is None or len(durs) != len(tok):
                if len(m) < len(tok):                        # fewer frames than tokens: unusable
                    self.skipped += 1
                    continue
                durs = rough_align(tok, m)
            n = int(sum(durs))
            m = m[:n]
            if len(m) < n:
                m = np.concatenate([m, np.repeat(m[-1:], n - len(m), 0)])
            self.ids.append(r["id"])
            who = r.get("speaker", "default")
            if who not in self.spk_names:
                self.spk_names.append(who)
            self.spk.append(self.spk_names.index(who))
            m = neutralize_mel(m)
            self.items.append((np.array(tok), np.array(durs), (m - self.mean) / self.std))
        json.dump(self.spk_names, open(sp_path, "w", encoding="utf-8"), ensure_ascii=False)

    def __len__(self):
        return len(self.items)

    def batch_spk(self, ids):
        return np.array([self.spk[i] for i in ids], np.int64)

    def speaker_stats(self, n_spk):
        """Per-speaker long-term mean (normalised) mel and mean log frames-per-token."""
        mean = np.zeros((max(1, n_spk), self.mean.shape[0]), np.float32); rate = np.zeros(max(1, n_spk), np.float32)
        for s in range(n_spk):
            its = [self.items[i] for i in range(len(self)) if self.spk[i] == s]
            if its:
                mean[s] = np.concatenate([m for _, _, m in its]).mean(0)
                rate[s] = np.mean([np.log(max(1.0, du[1:-1].mean())) for _, du, _ in its])
        return mean, rate

    def batch(self, ids):
        its = [self.items[i] for i in ids]
        T = max(len(t) for t, _, _ in its)
        M = max(len(m) for _, _, m in its)
        B = len(its)
        tok = np.zeros((B, T), np.int64); tm = np.zeros((B, T)); du = np.zeros((B, T), np.int64)
        mel = np.zeros((B, M, its[0][2].shape[1]), np.float32)
        for b, (t, d, m) in enumerate(its):
            tok[b, :len(t)] = t; tm[b, :len(t)] = 1; du[b, :len(d)] = d; mel[b, :len(m)] = m
        return tok, tm, du, mel


class Batcher:
    """Deterministic order from (seed, epoch, cursor) => exact resume."""

    def __init__(self, n, batch_size, seed=0):
        self.n, self.bs, self.seed = n, batch_size, seed
        self.epoch, self.cursor = 0, 0

    def next(self):
        per = self.n // self.bs
        if self.cursor >= per:
            self.epoch += 1
            self.cursor = 0
        order = np.random.default_rng(self.seed + self.epoch).permutation(self.n)
        ids = order[self.cursor * self.bs:(self.cursor + 1) * self.bs]
        self.cursor += 1
        return ids

    def state(self):
        return dict(epoch=self.epoch, cursor=self.cursor)

    def load(self, s):
        self.epoch, self.cursor = int(s["epoch"]), int(s["cursor"])
