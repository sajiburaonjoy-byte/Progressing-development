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
    """One FLEURS parquet file read row group by row group (range reads from the Hub, or a local/downloaded file)."""

    def __init__(self, split, token=None, local=None):
        import pyarrow.parquet as pq
        self.split, self.token, self.rel = split, token, f"{CONFIG}/{split}-00000-of-00001.parquet"
        self.local = local
        self._open()
        md = self.pf.metadata
        self.sizes = [md.row_group(i).num_rows for i in range(md.num_row_groups)]

    def _open(self):
        import pyarrow.parquet as pq
        if self.local:
            self.pf = pq.ParquetFile(self.local); return
        try:
            from huggingface_hub import HfFileSystem
            self._f = HfFileSystem(token=self.token).open(f"datasets/{REPO}/{self.rel}", "rb")
            self.pf = pq.ParquetFile(self._f)
        except Exception as e:                       # fall back: file goes to DISK (not RAM, not git)
            print(f"range reads unavailable ({type(e).__name__}: {e}); downloading the file to disk instead")
            from huggingface_hub import hf_hub_download
            self.local = hf_hub_download(REPO, self.rel, repo_type="dataset", token=self.token)
            self.pf = pq.ParquetFile(self.local)

    def rows(self, g, tries=3):
        """Rows of row group g, a few at a time; a dropped connection restarts the group and skips what was delivered."""
        done = 0
        for attempt in range(tries):
            try:
                seen = 0
                for batch in self.pf.iter_batches(batch_size=8, row_groups=[g], columns=COLS):
                    for r in batch.to_pylist():
                        seen += 1
                        if seen > done:
                            done += 1; yield r
                return
            except Exception as e:
                if attempt == tries - 1:
                    raise
                print(f"read error on group {g} ({type(e).__name__}); retry {attempt + 1}/{tries - 1}")
                time.sleep(5 * (attempt + 1)); self._open()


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
    order = np.random.default_rng(seed + 1000 * cs["epoch"]).permutation(G)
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
            gen = GENDER.get(r.get("gender"), "o")
            items.append(dict(id=int(r["id"]), uid=f"{split}_{int(r['id'])}_{g}_{len(items)}", split=split, gender=gen, sec=round(sec, 2), text=r.get("transcription", ""),
                              raw=r.get("raw_transcription", ""), tmp=tmp))
            sigs.append(signature(y))
        pos += 1
        log(f"  row group {g} done ({pos - cs['pos']} groups, {len(items)} utterances, {sum(i['sec'] for i in items) / 3600:.2f} h, {time.time() - t0:.0f}s)")
    if not items:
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
        fetch(ParquetSource(a.split, os.environ.get("HF_TOKEN") or None, a.parquet), a.split, a.n, a.out, a.work, a.seed)
    elif a.cmd == "commit":
        commit(a.work, a.minutes_used)
    else:
        status(a.work)


if __name__ == "__main__":
    main()
