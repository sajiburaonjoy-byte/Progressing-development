import json
import os
import pathlib
import numpy as np

from .units import UnitTrack, extract_units, load_audio, normalize, speaker_reference

AUDIO_EXTS = {".wav", ".flac", ".mp3", ".ogg", ".m4a"}
N_CONTENT = 32
N_STYLE_MAX = 96
N_STYLE_MIN = 48
MIN_TRACK = 8


def _files(d):
    return [p for p in sorted(pathlib.Path(d).rglob("*")) if p.suffix.lower() in AUDIO_EXTS and ".side." not in p.name]


def list_speakers(audio_root, stream_root, roles_path):
    roles = json.load(open(roles_path, encoding="utf-8"))
    train, unseen = {}, {}
    for name in roles.get("train", []):
        fs = _files(pathlib.Path(audio_root) / name)
        if fs:
            train[name] = fs
    for name in roles.get("unseen", []):
        fs = _files(pathlib.Path(audio_root) / name)
        if fs:
            unseen[name] = fs
    roots = [stream_root] + [r for r in roles.get("extra_train_roots", []) if r != stream_root]
    for root in roots:
        if root and os.path.isdir(root):
            for d in sorted(pathlib.Path(root).iterdir()):
                if d.is_dir() and not d.name.startswith("_"):
                    fs = _files(d)
                    if fs and d.name not in train:
                        train[d.name] = fs
    return train, unseen


def _track(path, spk, cache_dir, max_sec):
    st = os.stat(path)
    key = f"{spk}__{path.stem}__{st.st_size}.npz"
    cp = os.path.join(cache_dir, key)
    if os.path.isfile(cp):
        try:
            return UnitTrack.load(cp)
        except Exception:
            pass
    try:
        t = extract_units(load_audio(path, max_sec))
    except Exception:
        return None
    if t is not None:
        os.makedirs(cache_dir, exist_ok=True)
        t.save(cp)
    return t


class Speaker:
    def __init__(self, name, tracks):
        self.name = name
        self.tonic, self.e_ref = speaker_reference(tracks)
        self.tracks = [normalize(t, self.tonic, self.e_ref) for t in tracks if len(t) >= MIN_TRACK]
        self.train_segs, self.val_segs = [], []
        long_tracks = [i for i, t in enumerate(self.tracks) if len(t) >= 200]
        for i, t in enumerate(self.tracks):
            n = len(t)
            if i in long_tracks:
                cut = int(n * 0.9)
                self.train_segs.append((i, 0, cut))
                self.val_segs.append((i, cut, n))
            elif len(self.tracks) >= 10 and i % 10 == 9:
                self.val_segs.append((i, 0, n))
            else:
                self.train_segs.append((i, 0, n))

    def segs(self, split):
        return self.train_segs if split == "train" else self.val_segs

    def units(self, split):
        return sum(b - a for _, a, b in self.segs(split))


def load_speakers(files_by_speaker, cache_dir, max_sec=None, log=print):
    out = []
    for name, files in files_by_speaker.items():
        tracks = [t for t in (_track(p, name, cache_dir, max_sec) for p in files) if t is not None]
        if tracks:
            sp = Speaker(name, tracks)
            if sp.tracks:
                out.append(sp)
                log(f"  {name}: {len(sp.tracks)} recordings, {sum(len(t) for t in sp.tracks)} units, tonic {sp.tonic:.0f} Hz")
    return out


def _take(sp, split, rng, n, exclude=None, tries=8):
    segs = sp.segs(split)
    if not segs:
        return None
    pieces, total = [], 0
    for _ in range(tries):
        i, a, b = segs[int(rng.integers(len(segs)))]
        if exclude is not None and i == exclude[0] and len(sp.tracks) > 1 and len(segs) > 1 and (i, a, b) == exclude[1]:
            continue
        L = b - a
        if L < MIN_TRACK:
            continue
        w = min(L, n - total)
        s = a + int(rng.integers(0, L - w + 1))
        if exclude is not None and i == exclude[0]:
            lo, hi = exclude[2], exclude[3]
            if s < hi and s + w > lo:
                s2 = hi if hi + w <= b else max(a, lo - w)
                if s2 < a or s2 + w > b:
                    continue
                s = s2
        pieces.append(sp.tracks[i].sub(s, s + w))
        total += w
        if total >= N_STYLE_MIN:
            break
    return pieces if total >= MIN_TRACK else None


def style_matrix(pieces, scaler):
    rows = []
    for p in pieces:
        rows.append(np.stack([
            (p.length - scaler["length"][0]) / scaler["length"][1],
            p.pause_len / scaler["pause_len"][1],
            p.pitch / scaler["pitch"][1],
            p.voiced,
            p.slope / scaler["slope"][1],
            (p.energy - scaler["energy"][0]) / scaler["energy"][1],
        ], 1))
    return np.concatenate(rows, 0)[:N_STYLE_MAX].astype(np.float32)


def make_scaler(speakers):
    cat = lambda f, m=None: np.concatenate([getattr(t, f) if m is None else getattr(t, f)[getattr(t, m) > 0] for s in speakers for t in s.tracks])
    sc = {}
    for f, m in [("length", None), ("pause_len", "has_pause"), ("pitch", "voiced"), ("slope", "voiced"), ("energy", None)]:
        x = cat(f, m)
        sc[f] = [float(x.mean()), float(x.std() + 1e-6)]
    return sc


def content_window(sp, split, rng, n=N_CONTENT):
    segs = [s for s in sp.segs(split) if s[2] - s[1] >= MIN_TRACK]
    if not segs:
        return None
    w = np.array([s[2] - s[1] for s in segs], float)
    i, a, b = segs[int(rng.choice(len(segs), p=w / w.sum()))]
    L = min(n, b - a)
    s = a + int(rng.integers(0, b - a - L + 1))
    return sp.tracks[i].sub(s, s + L), (i, (i, a, b), s, s + L)


def collate(items, scaler):
    B = len(items)
    N = max(len(c) for c, _, _ in items)
    S = max(len(s) for _, s, _ in items)
    content = np.zeros((B, N, 10), np.float32)
    mask = np.zeros((B, N), bool)
    tg = {k: np.zeros((B, N), np.float32) for k in ["length", "has_pause", "pause_len", "pitch", "slope", "voiced", "energy"]}
    style = np.zeros((B, S, 6), np.float32)
    smask = np.zeros((B, S), bool)
    spk = np.zeros(B, np.int64)
    for b, (c, s, sid) in enumerate(items):
        n = len(c)
        content[b, :n] = c.content
        mask[b, :n] = True
        for k in tg:
            v = getattr(c, k)
            if k in scaler:
                v = (v - scaler[k][0]) / scaler[k][1]
            tg[k][b, :n] = v
        style[b, :len(s)] = s
        smask[b, :len(s)] = True
        spk[b] = sid
    return dict(content=content, mask=mask, style=style, smask=smask, spk=spk, **tg)


def sample_batch(speakers, scaler, rng, batch=32, split="train"):
    items = []
    while len(items) < batch:
        k = int(rng.integers(len(speakers)))
        sp = speakers[k]
        cw = content_window(sp, split, rng)
        if cw is None:
            continue
        c, (ti, seg, s0, s1) = cw
        pieces = _take(sp, split, rng, N_STYLE_MAX, exclude=(ti, seg, s0, s1))
        if pieces is None:
            continue
        items.append((c, style_matrix(pieces, scaler), k))
    return collate(items, scaler)


def eval_windows(speakers, scaler, split, style_pool=None, seed=0, max_windows=400):
    rng = np.random.default_rng(seed)
    items, owner = [], []
    for k, sp in enumerate(speakers):
        for (i, a, b) in sp.segs(split):
            for s in range(a, b - MIN_TRACK + 1, N_CONTENT):
                e = min(b, s + N_CONTENT)
                if e - s < MIN_TRACK:
                    continue
                c = sp.tracks[i].sub(s, e)
                pieces = _take(sp, split, rng, N_STYLE_MAX, exclude=(i, (i, a, b), s, e))
                if pieces is None:
                    continue
                other = None
                if style_pool:
                    op = style_pool[int(rng.integers(len(style_pool)))]
                    if op.name != sp.name:
                        pc = _take(op, "train", rng, N_STYLE_MAX)
                        other = style_matrix(pc, scaler) if pc else None
                items.append((c, style_matrix(pieces, scaler), other, k))
    if len(items) > max_windows:
        sel = rng.choice(len(items), max_windows, replace=False)
        items = [items[i] for i in sorted(sel)]
    return items
