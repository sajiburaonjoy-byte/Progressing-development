"""FLEURS shard logic without network: fake source with the same interface as ParquetSource.
python tests/test_fleurs.py"""
import io, json, os, sys, tempfile
import numpy as np
from scipy.io import wavfile
sys.path.insert(0, os.path.dirname(__file__)); sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from test_stage1 import fake_speech
from voicelab import fleurs, stage1

SR = 16000


class FakeSource:
    """12 row groups x 10 utterances; group g belongs to one of 4 voices (2 male, 2 female); audio is wav bytes like FLEURS."""
    VOICES = [(100, 1.0, 0), (120, 1.08, 0), (210, 1.0, 1), (240, 0.92, 1)]

    def __init__(self):
        self.sizes = [10] * 12; self.calls = []

    def rows(self, g):
        self.calls.append(g)
        f0, sh, gen = self.VOICES[g % 4]
        for k in range(10):
            y = fake_speech(f0, sh, 3 + k % 3, seed=g * 100 + k)
            b = io.BytesIO(); wavfile.write(b, SR, (y * 32767).astype(np.int16))
            yield dict(id=g * 10 + k, path="x.wav", audio={"bytes": b.getvalue(), "path": "x.wav"}, transcription=f"t{g}_{k}",
                       raw_transcription=f"R{g}_{k}", gender=gen, num_samples=len(y))


class DupIds(FakeSource):
    """real FLEURS reuses ids for other recordings (GitHub runs #2/#3 crashed on it; a later fix silently dropped the duplicates)"""
    def rows(self, g):
        for r in super().rows(g):
            r["id"] = r["id"] % 7
            yield r


def dup_regression():
    tmp = tempfile.mkdtemp(); out = os.path.join(tmp, "o")
    p = fleurs.fetch(DupIds(), "train", 25, out, os.path.join(tmp, "w"), log=lambda *a: None)
    n = sum(f.endswith(".wav") for _, _, fs in os.walk(out) for f in fs)
    assert p["utts"] == 30 and n == 30, (p["utts"], n)                 # nothing dropped
    assert len({i["uid"] for i in p["items"]}) == 30 and len({i["id"] for i in p["items"]}) < 30
    import numpy as _np
    for it in p["items"][:5]:                                          # each file holds ITS recording (text and audio stay paired)
        sr, y = wavfile.read(os.path.join(out, it["spk"], f"fleurs_{it['uid']}.wav"))
        g, k = [int(v) for v in it["text"][1:].split("_")]
        ref = fake_speech(*FakeSource.VOICES[g % 4][:2], 3 + k % 3, seed=g * 100 + k)
        assert abs(len(y) - len(ref)) <= 2, (len(y), len(ref))


def main():
    dup_regression()
    tmp = tempfile.mkdtemp(); work, out = os.path.join(tmp, "work"), os.path.join(tmp, "stream")
    src = FakeSource()
    p1 = fleurs.fetch(src, "train", 25, out, work, log=lambda *a: None)
    assert p1["utts"] == 30 and len(src.calls) == 3, (p1["utts"], src.calls)             # whole row groups until >= n
    spk = sorted(os.listdir(out)); assert all(s.startswith("fleurs_") for s in spk) and "_incoming" not in spk, spk
    n_wav = sum(f.endswith(".wav") for _, _, fs in os.walk(out) for f in fs); assert n_wav == 30, n_wav
    # fetch alone must not move the cursor -> a failed training run repeats the shard
    assert not os.path.exists(os.path.join(work, "fleurs", "cursor.json"))
    again = fleurs.fetch(FakeSource(), "train", 25, out, work, log=lambda *a: None)
    assert [i["id"] for i in again["items"]] == [i["id"] for i in p1["items"]], "same shard expected before commit"
    fleurs.commit(work, 100, log=lambda *a: None)
    cur = json.load(open(os.path.join(work, "fleurs", "cursor.json")))
    assert cur["train"]["pos"] == 3 and cur["train"]["utts"] == 30 and cur["minutes_used"] == 100, cur
    # second shard: next row groups, no overlap, same frozen centroids
    cen0 = open(os.path.join(work, "fleurs", "speakers.json")).read()
    p2 = fleurs.fetch(FakeSource(), "train", 25, out, work, log=lambda *a: None)
    assert not {i["id"] for i in p2["items"]} & {i["id"] for i in p1["items"]}, "shards overlap"
    assert open(os.path.join(work, "fleurs", "speakers.json")).read() == cen0, "centroids must stay frozen"
    fleurs.commit(work, 100, log=lambda *a: None)
    mf = [json.loads(l) for l in open(os.path.join(work, "fleurs", "manifest.jsonl"), encoding="utf-8")]
    assert len(mf) == 60 and all(m["text"] and m["spk"] for m in mf)
    # both genders end up in different groups; the same voice stays in one gender group
    gm = {m["spk"][7] for m in mf}; assert gm <= {"m", "f"} and len(gm) == 2, gm
    # wrap-around: after the last row group a new epoch starts
    for _ in range(3):
        fleurs.fetch(FakeSource(), "train", 25, out, work, log=lambda *a: None); fleurs.commit(work, 0, log=lambda *a: None)
    q = fleurs.fetch(FakeSource(), "train", 10, out, work, log=lambda *a: None); assert q["epoch"] == 1, q["epoch"]
    # stage 1 reads the shard folder together with another folder
    assert len(stage1.list_files([out, os.path.join(tmp, "missing")])) >= 10
    print("fleurs OK:", {k: len([m for m in mf if m["spk"] == k]) for k in sorted({m["spk"] for m in mf})})


if __name__ == "__main__":
    main()
