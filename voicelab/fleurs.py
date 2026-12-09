"""Bring Google FLEURS (Bengali, config bn_in) into the pipeline in SMALL SHARDS, never all at once.

  python -m voicelab.fleurs fetch  --split train --n 1000 --out data/_stream --work work
  python -m voicelab.fleurs commit --work work --minutes-used 120      # only after training succeeded
  python -m voicelab.fleurs status --work work

What happens
  * The parquet file stays on the Hugging Face server.  Only the row groups of the current shard are read (HTTP range
    reads, a few utterances at a time -> memory stays small).  If range reads fail the file is downloaded to the runner's
    DISK (never into git, never fully into RAM) and read the same way.
  * Row groups are visited in a fixed random order (seeded), so every shard mixes voices instead of one speaker only.
  * The shard becomes 16 kHz WAV files in OUT/<pseudo-speaker>/ ; OUT is a scratch folder (git-ignored, thrown away
    with the runner).  Nothing of the audio is committed.
  * FLEURS publishes no speaker id.  Pseudo-speakers are made from the metadata gender + a voice signature (average
    spectral envelope of the loud frames), clustered ONCE on the first shard; the centroids are then frozen
    (work/fleurs/speakers.json) so a later shard always lands in the same group.  This is an approximation of "one
    folder = one speaker": the unseen-voice test then means "held-out voice group", not "held-out person".
  * The cursor moves only with `commit`, i.e. after training worked.  A failed run repeats the same shard.
  * Transcripts are kept in work/fleurs/manifest.jsonl (small) for the later text stages; stage 1 never reads them.

The FLEURS file names are DISCOVERED from the Hub listing (parquet on main or refs/convert/parquet, else the tar.gz + tsv, else the official
Google storage tarball); a guessed path once gave HTTP 404.

Licence of the data: CC-BY-4.0 (Google FLEURS) - keep the attribution.
"""
import argparse
import io
import json
import math
import os
import shutil
import tempfile
import time

import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly

from . import audio

REPO, CONFIG = "google/fleurs", "bn_in"
COLS = ["id", "path", "audio", "transcription", "raw_transcription", "gender", "num_samples"]
GENDER = {0: "m", 1: "f", 2: "o", "male": "m", "female": "f", "other": "o"}
K_PER_GENDER = 3
MIN_SEC, MAX_SEC = 1.0, 45.0


# ----------------------------------------------------------------------------------------------- sources
class ParquetSource:
    """FLEURS parquet file(s), read row group by row group (range reads from the Hub when possible, else a disk copy)."""

    def __init__(self, split, token=None, local=None, rels=None, revision="main"):
        self.split, self.token, self.revision = split, token, revision
        self.rels = list(rels) if rels else [f"{CONFIG}/{split}-00000-of-00001.parquet"]
        self.locals = [local] if isinstance(local, str) else (list(local) if local else [None] * len(self.rels))
        self.pfs = [None] * len(self.rels)
        for i in range(len(self.rels)):
            self._open(i)
        self.index = []
        for i, pf in enumerate(self.pfs):
            md = pf.metadata
            self.index += [(i, j) for j in range(md.num_row_groups)]
        self.sizes = [self.pfs[i].metadata.row_group(j).num_rows for i, j in self.index]

    def _open(self, i):
        import pyarrow.parquet as pq
        if self.locals[i]:
            self.pfs[i] = pq.ParquetFile(self.locals[i]); return
        rel = self.rels[i]
        if self.revision == "main":
            try:
                from huggingface_hub import HfFileSystem
                self.pfs[i] = pq.ParquetFile(HfFileSystem(token=self.token).open(f"datasets/{REPO}/{rel}", "rb")); return
            except Exception as e:
                print(f"range reads unavailable ({type(e).__name__}: {e}); downloading the file to disk instead")
        from huggingface_hub import hf_hub_download
        self.locals[i] = hf_hub_download(REPO, rel, repo_type="dataset", revision=self.revision, token=self.token)
        self.pfs[i] = pq.ParquetFile(self.locals[i])

    def rows(self, g, tries=3):
        """Rows of row group g, a few at a time; a dropped connection restarts the group and skips what was delivered."""
        i, j = self.index[g]
        done = 0
        for attempt in range(tries):
            try:
                seen = 0
                cols = [c for c in COLS if c in self.pfs[i].schema_arrow.names]
                for batch in self.pfs[i].iter_batches(batch_size=8, row_groups=[j], columns=cols):
                    for r in batch.to_pylist():
                        seen += 1
                        if seen > done:
                            done += 1; yield r
                return
            except Exception as e:
                if attempt == tries - 1:
                    raise
                print(f"read error on group {g} ({type(e).__name__}); retry {attempt + 1}/{tries - 1}")
                time.sleep(5 * (attempt + 1)); self._open(i)


class TarSource:
    """FLEURS as a .tar.gz of wav files (+ a tsv with gender/transcripts), streamed from the beginning, never stored whole.

    Groups are consecutive chunks of CHUNK utterances in tar order; groups must be read in increasing order
    (sequential = True), the cursor therefore simply continues where the last shard stopped."""
    sequential = True
    CHUNK = 50

    def __init__(self, opener, meta=None, split="train", chunk=None, split_in_path=False):
        self.opener, self.meta, self.split, self.split_in_path = opener, meta or {}, split, split_in_path
        self.chunk = chunk or self.CHUNK
        n = len(self.meta) if self.meta else self.chunk * 200
        self.sizes = [self.chunk] * max(1, -(-n // self.chunk))
        self._it, self._gi, self._count = None, 0, 0

    def _members(self):
        import tarfile
        tar = tarfile.open(fileobj=self.opener(), mode="r|gz")
        for ti in tar:
            name = ti.name
            if not ti.isfile() or not name.lower().endswith((".wav", ".flac")):
                continue
            if self.split_in_path and f"/{self.split}/" not in name and f"/{'dev' if self.split == 'validation' else self.split}/" not in name:
                continue
            data = tar.extractfile(ti).read()
            yield name, data

    def rows(self, g, tries=2):
        if self._it is None or g < self._gi:
            self._it, self._gi, self._count = self._members(), 0, 0
        while self._gi < g:
            for _ in range(self.chunk):
                if next(self._it, None) is None:
                    break
            self._count += self.chunk; self._gi += 1
        for _ in range(self.chunk):
            item = next(self._it, None)
            if item is None:
                break
            name, data = item
            base = os.path.basename(name)
            m = self.meta.get(base, {})
            yield {"id": m.get("id", abs(hash(base)) % 10 ** 9), "path": name, "audio": {"bytes": data, "path": name},
                   "transcription": m.get("transcription", ""), "raw_transcription": m.get("raw", ""), "gender": m.get("gender")}
        self._gi = g + 1


def parse_tsv(text, split_filter=None):
    """FLEURS tsv (no header): id, file_name, raw transcription, transcription, tokens, num_samples, gender."""
    meta = {}
    for line in text.splitlines():
        c = line.rstrip("\n").split("\t")
        if len(c) < 7:
            continue
        try:
            rid = int(c[0])
        except ValueError:
            continue
        meta[c[1]] = {"id": rid, "raw": c[2], "transcription": c[3], "gender": c[6].strip().lower() or None}
    return meta


def _http_opener(url, token=None):
    import urllib.request

    def opener():
        req = urllib.request.Request(url, headers={"Authorization": f"Bearer {token}"} if token else {})
        return urllib.request.urlopen(req, timeout=120)
    return opener


SPLIT_ALIASES = {"train": ("train",), "validation": ("validation", "dev"), "test": ("test",)}
GOOGLE_STORAGE = "https://storage.googleapis.com/xtreme_translations/FLEURS102/{config}.tar.gz"


def choose(listings, split, config=CONFIG):
    """Pick the FLEURS files of this config/split out of {revision: [repo files]}; returns a plan dict or None."""
    names = SPLIT_ALIASES.get(split, (split,))
    def in_split(path):
        parts = path.replace("\\", "/").split("/")
        stem = parts[-1].split(".")[0].split("-")[0]
        return any(stem == n or n in parts[:-1] for n in names)
    for rev, files in listings.items():
        pq = sorted(f for f in files if f.endswith(".parquet") and config in f and in_split(f))
        if pq:
            return {"kind": "parquet", "revision": rev, "files": pq}
    for rev, files in listings.items():
        tars = sorted(f for f in files if f.endswith((".tar.gz", ".tgz")) and config in f)
        sel = [f for f in tars if in_split(f)] or []
        if sel:
            tsv = [f for f in files if f.endswith(".tsv") and config in f and in_split(f)]
            return {"kind": "tar", "revision": rev, "tar": sel[0], "tsv": tsv[0] if tsv else None, "split_in_path": False}
    return None


def list_repo(token=None, log=print):
    from huggingface_hub import HfApi
    api, out = HfApi(token=token), {}
    for rev in ("main", "refs/convert/parquet"):
        try:
            out[rev] = list(api.list_repo_files(REPO, repo_type="dataset", revision=rev))
            log(f"  {rev}: {len(out[rev])} files")
        except Exception as e:
            log(f"  {rev}: cannot list ({type(e).__name__}: {str(e)[:120]})")
    return out


def open_source(split, token=None, local=None, log=print, listings=None):
    """Find FLEURS bn_in on the Hub (file names are discovered, never guessed) and fall back to the official tarball."""
    if local:
        return ParquetSource(split, token, local)
    log(f"looking for {REPO} {CONFIG} {split} on the Hub")
    try:
        listings = listings if listings is not None else list_repo(token, log)
    except Exception as e:
        log(f"  Hub listing failed ({type(e).__name__}: {e})"); listings = {}
    plan = choose(listings, split)
    errors = []
    if plan and plan["kind"] == "parquet":
        log(f"  using parquet {plan['revision']}: {plan['files']}")
        try:
            return ParquetSource(split, token, rels=plan["files"], revision=plan["revision"])
        except Exception as e:
            errors.append(f"parquet {plan['files']}: {type(e).__name__}: {e}")
            log(f"  parquet failed: {errors[-1]}")
    if plan and plan["kind"] == "tar":
        log(f"  using tarball {plan['tar']} (+ {plan['tsv']})")
        try:
            from huggingface_hub import hf_hub_url, hf_hub_download
            meta = {}
            if plan["tsv"]:
                meta = parse_tsv(open(hf_hub_download(REPO, plan["tsv"], repo_type="dataset", revision=plan["revision"], token=token), encoding="utf-8").read())
            return TarSource(_http_opener(hf_hub_url(REPO, plan["tar"], repo_type="dataset", revision=plan["revision"]), token), meta, split)
        except Exception as e:
            errors.append(f"tarball {plan['tar']}: {type(e).__name__}: {e}")
            log(f"  tarball failed: {errors[-1]}")
    url = GOOGLE_STORAGE.format(config=CONFIG)
    log(f"  trying the official Google storage tarball {url}")
    try:
        import urllib.request
        urllib.request.urlopen(urllib.request.Request(url, method="HEAD"), timeout=60).close()
        return TarSource(_http_opener(url), {}, split, split_in_path=True)
    except Exception as e:
        errors.append(f"google storage: {type(e).__name__}: {e}")
    hint = sorted({f for fs in listings.values() for f in fs if CONFIG in f or "bn" in f.split("/")[0]})[:40]
    raise SystemExit("FLEURS could not be opened. Tried: " + " | ".join(errors or ["no matching file on the Hub"]) + "\nfiles on the Hub mentioning bn: " + json.dumps(hint))


def guess_gender(y):
    """'f' / 'm' from the median pitch when the metadata has no gender (rough: above 165 Hz = female)."""
    from . import pitch
    t, f, _ = pitch.track_f0(y[: 10 * audio.SR], audio.SR, step=0.02)
    v = f[f > 0]
    return ("f" if np.median(v) > 165 else "m") if len(v) > 20 else "o"


# ----------------------------------------------------------------------------------------------- helpers
def decode(cell):
    """FLEURS audio cell {"bytes","path"} -> float32 mono 16 kHz."""
    b = cell["bytes"]
    try:
        sr, y = wavfile.read(io.BytesIO(b))
    except Exception:                                # not a plain wav: let ffmpeg do it
        from .preprocess import load_any
        with tempfile.NamedTemporaryFile(suffix=".bin") as f:
            f.write(b); f.flush(); return load_any(f.name).astype(np.float32)
    if y.dtype.kind in "iu":
        y = y.astype(np.float32) / float(np.iinfo(y.dtype).max + 1)
    else:
        y = y.astype(np.float32)
    if y.ndim > 1:
        y = y.mean(1)
    if sr != audio.SR:
        g = math.gcd(int(sr), audio.SR); y = resample_poly(y, audio.SR // g, int(sr) // g).astype(np.float32)
    return y


def signature(y):
    """Voice signature: average log-mel of the loudest 40 % of frames, level removed (shape of the spectral envelope)."""
    lm = audio.log_mel(y); lvl = lm.mean(1)
    s = lm[lvl >= np.percentile(lvl, 60)].mean(0)
    return (s - s.mean()).astype(np.float32)


def kmeans(x, k, seed=0, iters=20):
    rng = np.random.default_rng(seed)
    c = [x[rng.integers(len(x))]]
    for _ in range(1, k):                            # k-means++ start
        d = np.min([((x - ci) ** 2).sum(1) for ci in c], axis=0)
        c.append(x[rng.choice(len(x), p=d / d.sum())] if d.sum() > 0 else x[rng.integers(len(x))])
    c = np.array(c)
    for _ in range(iters):
        a = ((x[:, None] - c[None]) ** 2).sum(2).argmin(1)
        for j in range(k):
            if (a == j).any():
                c[j] = x[a == j].mean(0)
    return c


def _jload(p, default):
    return json.load(open(p)) if os.path.exists(p) else default


def _jsave(p, obj):
    os.makedirs(os.path.dirname(p), exist_ok=True)
    json.dump(obj, open(p + ".tmp", "w"), ensure_ascii=False, indent=1); os.replace(p + ".tmp", p)


def assign(sigs, genders, spk_path):
    """Pseudo-speaker name per utterance; centroids come from the first shard and are frozen afterwards."""
    cen = _jload(spk_path, None)
    if cen is None:
        cen = {}
        for g in sorted(set(genders)):
            x = np.array([s for s, gg in zip(sigs, genders) if gg == g])
            k = max(1, min(K_PER_GENDER, len(x) // 10))
            cen[g] = kmeans(x, k).tolist()
        _jsave(spk_path, cen)
    names = []
    for s, g in zip(sigs, genders):
        c = np.array(cen.get(g) or cen[sorted(cen)[0]])
        names.append(f"fleurs_{g}{int(((c - s) ** 2).sum(1).argmin())}")
    return names


# ----------------------------------------------------------------------------------------------- commands
def fetch(source, split, n, out, work, seed=0, log=print):
    """Read whole row groups (random but fixed order) until at least n usable utterances are on disk."""
    wd = os.path.join(work, "fleurs"); os.makedirs(wd, exist_ok=True)
    cur = _jload(os.path.join(wd, "cursor.json"), {})
    cs = cur.setdefault(split, {"epoch": 0, "pos": 0, "utts": 0, "hours": 0.0})
    G = len(source.sizes)
    if cs["pos"] >= G:
        cs["epoch"] += 1; cs["pos"] = 0; log(f"{split}: all {G} row groups seen, starting epoch {cs['epoch'] + 1}")
    order = np.arange(G) if getattr(source, "sequential", False) else np.random.default_rng(seed + 1000 * cs["epoch"]).permutation(G)
    scratch = os.path.join(out, "_incoming"); shutil.rmtree(out, ignore_errors=True); os.makedirs(scratch)
    items, sigs, pos, t0 = [], [], cs["pos"], time.time()
    while pos < G and len(items) < n:
        g = int(order[pos])
        for r in source.rows(g):
            y = decode(r["audio"]); sec = len(y) / audio.SR
            if sec < MIN_SEC or sec > MAX_SEC or np.abs(y).max() < 1e-4:
                continue
            tmp = os.path.join(scratch, f"{split}_{int(r['id'])}_{len(items)}.wav")
            wavfile.write(tmp, audio.SR, (np.clip(y, -1, 1) * 32767).astype(np.int16))
            gen = GENDER.get(r.get("gender"), "o") if r.get("gender") is not None else guess_gender(y)
            items.append(dict(id=int(r["id"]), uid=f"{split}_{int(r['id'])}_{g}_{len(items)}", split=split, gender=gen, sec=round(sec, 2), text=r.get("transcription", ""),
                              raw=r.get("raw_transcription", ""), tmp=tmp))
            sigs.append(signature(y))
        pos += 1
        log(f"  row group {g} done ({pos - cs['pos']} groups, {len(items)} utterances, {sum(i['sec'] for i in items) / 3600:.2f} h, {time.time() - t0:.0f}s)")
    if not items:
        if getattr(source, "sequential", False) and cs["pos"] > 0:
            cs["epoch"] += 1; cs["pos"] = 0
            _jsave(os.path.join(wd, "cursor.json"), cur)
            raise SystemExit("the tarball is used up; the cursor was reset to the start, run the fetch again for the next epoch")
        raise SystemExit("nothing fetched")
    valid_pairs = []
    for it, sg in zip(items, sigs):
        tmp_path = it.pop("tmp", None)
        if tmp_path and os.path.isfile(tmp_path) and os.path.getsize(tmp_path) > 44:
            valid_pairs.append((it, sg, tmp_path))
        else:
            log(f"  skip missing/empty wav for {it.get('split')}_{it.get('id')}: {tmp_path}")
    if not valid_pairs:
        raise SystemExit("nothing valid fetched")
    items = [x[0] for x in valid_pairs]
    sigs = [x[1] for x in valid_pairs]
    tmp_paths = [x[2] for x in valid_pairs]
    names = assign(sigs, [i["gender"] for i in items], os.path.join(wd, "speakers.json"))
    kept_items = []
    for it, nm, tmp_path in zip(items, names, tmp_paths):
        d = os.path.join(out, nm); os.makedirs(d, exist_ok=True)
        dst = os.path.join(d, f"fleurs_{it.get('uid') or it['split'] + '_' + str(it['id'])}.wav")
        if not tmp_path or not os.path.isfile(tmp_path) or os.path.getsize(tmp_path) <= 44:
            log(f"  skip missing/empty wav before move: {tmp_path} -> {dst}")
            continue
        os.replace(tmp_path, dst)
        it["spk"] = nm
        kept_items.append(it)
    if not kept_items:
        raise SystemExit("nothing moved")
    items = kept_items
    shutil.rmtree(scratch)
    pend = dict(split=split, new_pos=pos, epoch=cs["epoch"], utts=len(items), hours=sum(i["sec"] for i in items) / 3600, items=items)
    _jsave(os.path.join(wd, "pending.json"), pend)
    by = {}
    for i in items:
        by[i["spk"]] = by.get(i["spk"], 0) + i["sec"] / 60
    log(f"shard ready: {len(items)} utterances, {pend['hours']:.2f} h in {out}; minutes per pseudo-speaker: " + ", ".join(f"{k} {v:.0f}" for k, v in sorted(by.items())))
    return pend


def commit(work, minutes_used=0.0, log=print):
    wd = os.path.join(work, "fleurs"); pp = os.path.join(wd, "pending.json")
    if not os.path.exists(pp):
        log("no pending shard"); return None
    pend = json.load(open(pp)); cur = _jload(os.path.join(wd, "cursor.json"), {})
    cs = cur.setdefault(pend["split"], {"epoch": 0, "pos": 0, "utts": 0, "hours": 0.0})
    cs.update(epoch=pend["epoch"], pos=pend["new_pos"], utts=cs["utts"] + pend["utts"], hours=round(cs["hours"] + pend["hours"], 3))
    cur["minutes_used"] = round(cur.get("minutes_used", 0.0) + float(minutes_used), 1)
    with open(os.path.join(wd, "manifest.jsonl"), "a", encoding="utf-8") as f:
        for it in pend["items"]:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")
    _jsave(os.path.join(wd, "cursor.json"), cur); os.remove(pp)
    log(f"committed: {cs}, workflow minutes used so far (estimate) {cur['minutes_used']}")
    return cur


def status(work, log=print):
    cur = _jload(os.path.join(work, "fleurs", "cursor.json"), {})
    log(json.dumps(cur, indent=1) if cur else "nothing fetched yet")
    return cur


def main(argv=None):
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fetch"); f.add_argument("--split", default="train", choices=["train", "validation", "test"])
    f.add_argument("--n", type=int, default=1000, help="at least this many utterances (whole row groups are read)")
    f.add_argument("--out", default="data/_stream"); f.add_argument("--work", default="work")
    f.add_argument("--seed", type=int, default=0); f.add_argument("--parquet", help="use this local parquet file instead of the Hub")
    c = sub.add_parser("commit"); c.add_argument("--work", default="work"); c.add_argument("--minutes-used", type=float, default=0.0)
    s = sub.add_parser("status"); s.add_argument("--work", default="work")
    a = ap.parse_args(argv)
    if a.cmd == "fetch":
        fetch(open_source(a.split, os.environ.get("HF_TOKEN") or None, a.parquet), a.split, a.n, a.out, a.work, a.seed)
    elif a.cmd == "commit":
        commit(a.work, a.minutes_used)
    else:
        status(a.work)


if __name__ == "__main__":
    main()
