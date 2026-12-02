"""Bring Google FLEURS (Bengali, config bn_in) into the pipeline in SMALL SHARDS, never all at once.

  python -m voicelab.fleurs fetch  --split train --n 1400 --out data/_stream --work work
  python -m voicelab.fleurs commit --work work --minutes-used 120      # only after training succeeded
  python -m voicelab.fleurs status --work work

What happens
  * The Hub source downloads the current parquet shard to runner DISK (never into git or fully into RAM) and reads it
    in small batches. The local ParquetSource can also read a local parquet file row-group by row-group.
  * Source shards are visited in a fixed random order (seeded), so each fetch is repeatable and source coverage is trackable.
  * The shard becomes 16 kHz WAV files in OUT/<pseudo-speaker>/ ; OUT is a scratch folder (git-ignored, thrown away
    with the runner).  Nothing of the audio is committed.
  * FLEURS publishes no speaker id. Temporary voice groups are formed from acoustic signatures only, without
    reading gender metadata. Frozen centroids keep later shards in stable groups. These groups are used only for
    balanced sampling and held-out evaluation; they are not model inputs or speaker identities.
  * The cursor moves only with `commit`, i.e. after training worked.  A failed run repeats the same shard.
  * Transcripts are kept in work/fleurs/manifest.jsonl (small) for the later text stages; stage 1 never reads them.

Licence of the data: CC-BY-4.0 (Google FLEURS) - keep the attribution.
"""
import argparse
import io
import json
import hashlib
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
COLS = ["id", "path", "audio", "transcription", "raw_transcription", "num_samples"]
K_VOICE_GROUPS = 6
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


def assign(sigs, spk_path):
    """Assign anonymous acoustic groups; no gender or speaker-identity metadata is used."""
    cen = _jload(spk_path, None)
    if cen is None:
        x = np.asarray(sigs, dtype=np.float32)
        k = max(1, min(K_VOICE_GROUPS, len(x) // 10))
        cen = kmeans(x, k).tolist()
        _jsave(spk_path, cen)
    c = np.asarray(cen, dtype=np.float32)
    return [f"voice_group_{int(((c - sig) ** 2).sum(1).argmin()):02d}" for sig in sigs]



# ----------------------------------------------------------------------------------------------- commands
def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def _source_locator(source, split, source_index, row_index):
    files = getattr(source, "files", None)
    source_file = files[source_index] if files is not None and source_index < len(files) else getattr(source, "rel", None)
    return {
        "split": split,
        "source_type": type(source).__name__,
        "source_index": int(source_index),
        "source_file": source_file,
        "source_revision": getattr(source, "revision", None),
        "source_row_group": int(source_index) if type(source).__name__ == "ParquetSource" else None,
        "source_row_index": int(row_index),
    }


def validate_pending(work, audio_root="data/_stream", log=print):
    """Verify every pending audio/transcript pair before training or cursor advancement."""
    pp = os.path.join(work, "fleurs", "pending.json")
    if not os.path.isfile(pp):
        raise SystemExit("no pending shard to validate")
    pend = json.load(open(pp, encoding="utf-8"))
    items = pend.get("items", [])
    if not items:
        raise SystemExit("pending shard contains no records")
    seen = set()
    total_sec = 0.0
    for index, item in enumerate(items):
        uid = item.get("uid")
        if not uid or uid in seen:
            raise SystemExit(f"duplicate or missing UID at pending record {index}: {uid!r}")
        seen.add(uid)
        if not str(item.get("text", "")).strip():
            raise SystemExit(f"missing transcript for {uid}")
        rel = item.get("shard_audio_relpath")
        if not rel or os.path.isabs(rel) or ".." in rel.replace("\\", "/").split("/"):
            raise SystemExit(f"invalid audio_relpath for {uid}: {rel!r}")
        path = os.path.join(audio_root, *rel.replace("\\", "/").split("/"))
        if not os.path.isfile(path) or os.path.getsize(path) <= 44:
            raise SystemExit(f"missing or empty audio for {uid}: {path}")
        if _sha256(path) != item.get("audio_sha256"):
            raise SystemExit(f"audio checksum mismatch for {uid}: {path}")
        try:
            sr, y = wavfile.read(path, mmap=True)
        except Exception as e:
            raise SystemExit(f"invalid WAV for {uid}: {type(e).__name__}: {e}")
        if int(sr) != audio.SR or getattr(y, "ndim", 1) != 1:
            raise SystemExit(f"unexpected audio format for {uid}: sample_rate={sr}, shape={getattr(y, 'shape', None)}")
        duration = len(y) / float(sr)
        if abs(duration - float(item.get("sec", 0))) > 0.03:
            raise SystemExit(f"duration mismatch for {uid}: file={duration:.3f}s manifest={item.get('sec')}s")
        locator = item.get("source_locator") or {}
        if locator.get("split") != item.get("split") or locator.get("source_row_index") is None:
            raise SystemExit(f"incomplete source locator for {uid}")
        total_sec += duration
    if int(pend.get("utts", -1)) != len(items) or int(pend.get("unique_uids", -1)) != len(seen):
        raise SystemExit("pending shard summary does not match its records")
    log(f"dataset integrity PASS: {len(items)} unique audio/text pairs, {total_sec / 3600:.3f} hours, SHA-256 and source locators verified")
    return {"utts": len(items), "unique_uids": len(seen), "hours": total_sec / 3600}


def _migrate_legacy_manifest(wd, existing):
    """Keep old transcript-only records separate; their audio pairing cannot be proven."""
    legacy_path = os.path.join(wd, "manifest_legacy_unverified.jsonl")
    verified = []
    legacy = []
    for row in existing:
        if row.get("uid") and row.get("audio_sha256") and row.get("source_locator") and row.get("shard_audio_relpath"):
            verified.append(row)
        else:
            row = dict(row)
            row.pop("gender", None)
            row.pop("spk", None)
            row["pairing_status"] = "legacy_unverified"
            legacy.append(row)
    if legacy:
        with open(legacy_path, "a", encoding="utf-8") as f:
            for row in legacy:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
    return verified, len(legacy)


def migrate_legacy_state(work, log=print):
    """Quarantine old records whose audio pairing and gender-derived grouping are not verifiable."""
    wd = os.path.join(work, "fleurs")
    os.makedirs(wd, exist_ok=True)
    manifest_path = os.path.join(wd, "manifest.jsonl")
    migrated = 0
    if os.path.isfile(manifest_path):
        existing = [json.loads(line) for line in open(manifest_path, encoding="utf-8") if line.strip()]
        verified, migrated = _migrate_legacy_manifest(wd, existing)
        with open(manifest_path + ".tmp", "w", encoding="utf-8") as f:
            for row in verified:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        os.replace(manifest_path + ".tmp", manifest_path)
    old_centroids = os.path.join(wd, "speakers.json")
    archived_centroids = os.path.join(wd, "speakers_legacy_unverified.json")
    if os.path.isfile(old_centroids):
        if not os.path.exists(archived_centroids):
            old = json.load(open(old_centroids, encoding="utf-8"))
            if isinstance(old, dict):
                values = [old[k] for k in sorted(old)]
                archived = {f"legacy_acoustic_group_{i:02d}": value for i, value in enumerate(values)}
            else:
                archived = old
            with open(archived_centroids, "w", encoding="utf-8") as f:
                json.dump(archived, f)
        os.remove(old_centroids)
    state_path = os.path.join(work, "state.json")
    if os.path.isfile(state_path):
        state = json.load(open(state_path, encoding="utf-8"))
        for key in ("held", "train"):
            state[key] = [name for name in state.get(key, []) if not str(name).startswith("fleurs_")]
        with open(state_path + ".tmp", "w", encoding="utf-8") as f:
            json.dump(state, f, ensure_ascii=False)
        os.replace(state_path + ".tmp", state_path)
    log(f"legacy migration: {migrated} transcript-only records quarantined; old gender-derived grouping metadata excluded from active Stage-1 state")
    return migrated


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
        for row_index, r in enumerate(source.rows(g)):
            y = decode(r["audio"]); sec = len(y) / audio.SR
            if sec < MIN_SEC or sec > MAX_SEC or np.abs(y).max() < 1e-4:
                continue
            source_id = int(r["id"])
            # The source ID is retained, but the row-group/row key makes every recording unique
            # even if a dataset export repeats an ID. Audio and transcript always share this UID.
            uid = f"{split}_src{g:05d}_row{row_index:06d}_id{source_id}"
            tmp = os.path.join(scratch, uid + ".wav")
            wavfile.write(tmp, audio.SR, (np.clip(y, -1, 1) * 32767).astype(np.int16))
            items.append(dict(uid=uid, id=source_id, split=split, sec=round(sec, 2), text=r.get("transcription", ""),
                              raw=r.get("raw_transcription", ""), source_locator=_source_locator(source, split, g, row_index),
                              audio_sha256=_sha256(tmp), tmp=tmp))
            sigs.append(signature(y))
        pos += 1
        log(f"  source shard {g} done ({pos - cs['pos']} shards, {len(items)} utterances, {sum(i['sec'] for i in items) / 3600:.2f} h, {time.time() - t0:.0f}s)")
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
    names = assign(sigs, os.path.join(wd, "voice_clusters.json"))
    kept_items = []
    for it, nm, tmp_path in zip(items, names, tmp_paths):
        d = os.path.join(out, nm); os.makedirs(d, exist_ok=True)
        dst = os.path.join(d, f"{it['uid']}.wav")
        if not tmp_path or not os.path.isfile(tmp_path) or os.path.getsize(tmp_path) <= 44:
            log(f"  skip missing/empty wav before move: {tmp_path} -> {dst}")
            continue
        os.replace(tmp_path, dst)
        it["spk"] = nm
        it["shard_audio_relpath"] = os.path.relpath(dst, out).replace(os.sep, "/")
        it["audio_storage_status"] = "ephemeral_shard; rehydrate from source_locator for later stages"
        kept_items.append(it)
    if not kept_items:
        raise SystemExit("nothing moved")
    items = kept_items
    shutil.rmtree(scratch)
    source_ids = [i["id"] for i in items]
    pend = dict(split=split, new_pos=pos, epoch=cs["epoch"], utts=len(items),
                unique_uids=len({i["uid"] for i in items}),
                duplicate_source_ids=len(source_ids) - len(set(source_ids)),
                hours=sum(i["sec"] for i in items) / 3600, items=items)
    _jsave(os.path.join(wd, "pending.json"), pend)
    by = {}
    for i in items:
        by[i["spk"]] = by.get(i["spk"], 0) + i["sec"] / 60
    log(f"shard ready: {len(items)} utterances, {pend['hours']:.2f} h, {pend['duplicate_source_ids']} repeated source IDs, "
        f"{pend['unique_uids']} unique audio/text keys in {out}; minutes per anonymous voice group: " + ", ".join(f"{k} {v:.0f}" for k, v in sorted(by.items())))
    validate_pending(work, out, log)
    return pend


def commit(work, minutes_used=0.0, audio_root="data/_stream", log=print):
    wd = os.path.join(work, "fleurs"); pp = os.path.join(wd, "pending.json")
    if not os.path.exists(pp):
        log("no pending shard"); return None
    validate_pending(work, audio_root, log)
    pend = json.load(open(pp, encoding="utf-8")); cur = _jload(os.path.join(wd, "cursor.json"), {})
    cs = cur.setdefault(pend["split"], {"epoch": 0, "pos": 0, "utts": 0, "hours": 0.0})
    cs.update(epoch=pend["epoch"], pos=pend["new_pos"], utts=cs["utts"] + pend["utts"], hours=round(cs["hours"] + pend["hours"], 3))
    cur["minutes_used"] = round(cur.get("minutes_used", 0.0) + float(minutes_used), 1)
    manifest_path = os.path.join(wd, "manifest.jsonl")
    existing = [json.loads(line) for line in open(manifest_path, encoding="utf-8") if line.strip()] if os.path.exists(manifest_path) else []
    verified, migrated = _migrate_legacy_manifest(wd, existing)
    known = {row["uid"] for row in verified}
    added = 0
    with open(manifest_path + ".tmp", "w", encoding="utf-8") as f:
        for row in verified:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
        for it in pend["items"]:
            if it["uid"] in known:
                continue
            f.write(json.dumps(it, ensure_ascii=False) + "\n")
            known.add(it["uid"]); added += 1
    os.replace(manifest_path + ".tmp", manifest_path)
    _jsave(os.path.join(wd, "cursor.json"), cur); os.remove(pp)
    log(f"committed: {cs}, added {added} verified pairs, quarantined {migrated} legacy unverified records; workflow minutes used so far (estimate) {cur['minutes_used']}")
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
    c.add_argument("--audio-root", default="data/_stream")
    v = sub.add_parser("validate"); v.add_argument("--work", default="work"); v.add_argument("--audio-root", default="data/_stream")
    m = sub.add_parser("migrate"); m.add_argument("--work", default="work")
    s = sub.add_parser("status"); s.add_argument("--work", default="work")
    a = ap.parse_args(argv)
    if a.cmd == "fetch":
        fetch(ParquetSource(a.split, os.environ.get("HF_TOKEN") or None, a.parquet), a.split, a.n, a.out, a.work, a.seed)
    elif a.cmd == "commit":
        commit(a.work, a.minutes_used, a.audio_root)
    elif a.cmd == "validate":
        validate_pending(a.work, a.audio_root)
    elif a.cmd == "migrate":
        migrate_legacy_state(a.work)
    else:
        status(a.work)


if __name__ == "__main__":
    main()
