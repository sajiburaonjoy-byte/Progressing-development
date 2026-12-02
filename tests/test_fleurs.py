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
    """12 row groups x 10 utterances; four acoustic profiles; audio is wav bytes like FLEURS."""
    VOICES = [(100, 1.0), (120, 1.08), (210, 1.0), (240, 0.92)]

    def __init__(self):
        self.sizes = [10] * 12; self.calls = []

    def rows(self, g):
        self.calls.append(g)
        f0, sh = self.VOICES[g % 4]
        for k in range(10):
            y = fake_speech(f0, sh, 3 + k % 3, seed=g * 100 + k)
            b = io.BytesIO(); wavfile.write(b, SR, (y * 32767).astype(np.int16))
            yield dict(id=g * 10 + k, path="x.wav", audio={"bytes": b.getvalue(), "path": "x.wav"}, transcription=f"t{g}_{k}",
                       raw_transcription=f"R{g}_{k}", num_samples=len(y))


def main():
    tmp = tempfile.mkdtemp(); work, out = os.path.join(tmp, "work"), os.path.join(tmp, "stream")
    src = FakeSource()
    p1 = fleurs.fetch(src, "train", 25, out, work, log=lambda *a: None)
    assert p1["utts"] == 30 and len(src.calls) == 3, (p1["utts"], src.calls)             # whole row groups until >= n
    spk = sorted(os.listdir(out)); assert all(s.startswith("voice_group_") for s in spk) and "_incoming" not in spk, spk
    n_wav = sum(f.endswith(".wav") for _, _, fs in os.walk(out) for f in fs); assert n_wav == 30, n_wav
    # fetch alone must not move the cursor -> a failed training run repeats the shard
    assert not os.path.exists(os.path.join(work, "fleurs", "cursor.json"))
    again = fleurs.fetch(FakeSource(), "train", 25, out, work, log=lambda *a: None)
    assert [i["id"] for i in again["items"]] == [i["id"] for i in p1["items"]], "same shard expected before commit"
    fleurs.commit(work, 100, audio_root=out, log=lambda *a: None)
    cur = json.load(open(os.path.join(work, "fleurs", "cursor.json")))
    assert cur["train"]["pos"] == 3 and cur["train"]["utts"] == 30 and cur["minutes_used"] == 100, cur
    # second shard: next row groups, no overlap, same frozen centroids
    cen0 = open(os.path.join(work, "fleurs", "voice_clusters.json")).read()
    p2 = fleurs.fetch(FakeSource(), "train", 25, out, work, log=lambda *a: None)
    assert not {i["id"] for i in p2["items"]} & {i["id"] for i in p1["items"]}, "shards overlap"
    assert open(os.path.join(work, "fleurs", "voice_clusters.json")).read() == cen0, "centroids must stay frozen"
    fleurs.commit(work, 100, audio_root=out, log=lambda *a: None)
    mf = [json.loads(l) for l in open(os.path.join(work, "fleurs", "manifest.jsonl"), encoding="utf-8")]
    assert len(mf) == 60 and all(m["text"] and m["spk"] for m in mf)
    # Every committed record has a stable source locator, an audio path and a checksum.
    assert len({m["uid"] for m in mf}) == len(mf)
    assert all("gender" not in m and m["audio_sha256"] and m["shard_audio_relpath"] for m in mf)
    assert all(m["audio_storage_status"].startswith("ephemeral_shard") for m in mf)
    assert all(m["source_locator"]["source_row_index"] is not None for m in mf)
    assert os.path.exists(os.path.join(work, "fleurs", "voice_clusters.json"))
    # wrap-around: after the last row group a new epoch starts
    for _ in range(3):
        fleurs.fetch(FakeSource(), "train", 25, out, work, log=lambda *a: None); fleurs.commit(work, 0, audio_root=out, log=lambda *a: None)
    q = fleurs.fetch(FakeSource(), "train", 10, out, work, log=lambda *a: None); assert q["epoch"] == 1, q["epoch"]
    fleurs.commit(work, 0, audio_root=out, log=lambda *a: None)
    all_rows = [json.loads(l) for l in open(os.path.join(work, "fleurs", "manifest.jsonl"), encoding="utf-8")]
    assert len(all_rows) == len({m["uid"] for m in all_rows}), "repeated epochs must not duplicate transcript manifest rows"
    # Repeated source IDs still receive unique audio/transcript keys and cannot overwrite one another.
    class DuplicateIdSource:
        sizes = [1]
        def rows(self, g):
            for j, phrase in enumerate(("first transcript", "second transcript")):
                y = fake_speech(130 + 20*j, 1.0, 5, seed=900+j)
                b = io.BytesIO(); wavfile.write(b, SR, (y * 32767).astype(np.int16))
                yield dict(id=77, path="same.wav", audio={"bytes": b.getvalue(), "path": "same.wav"},
                           transcription=phrase, raw_transcription=phrase, num_samples=len(y))
    dup_work, dup_out = os.path.join(tmp, "dup_work"), os.path.join(tmp, "dup_stream")
    dup = fleurs.fetch(DuplicateIdSource(), "train", 2, dup_out, dup_work, log=lambda *a: None)
    assert dup["utts"] == 2 and dup["duplicate_source_ids"] == 1 and dup["unique_uids"] == 2, dup
    assert len({i["uid"] for i in dup["items"]}) == 2
    assert len([f for _, _, fs in os.walk(dup_out) for f in fs if f.endswith(".wav")]) == 2
    assert {i["text"] for i in dup["items"]} == {"first transcript", "second transcript"}
    fleurs.commit(dup_work, 0, audio_root=dup_out, log=lambda *a: None)
    dup_manifest = [json.loads(l) for l in open(os.path.join(dup_work, "fleurs", "manifest.jsonl"), encoding="utf-8")]
    assert len(dup_manifest) == 2 and {m["text"] for m in dup_manifest} == {"first transcript", "second transcript"}
    assert len({m["audio_sha256"] for m in dup_manifest}) == 2
    # A changed or missing audio file must block validation and commit.
    bad_work, bad_out = os.path.join(tmp, "bad_work"), os.path.join(tmp, "bad_out")
    bad = fleurs.fetch(DuplicateIdSource(), "train", 2, bad_out, bad_work, log=lambda *a: None)
    bad_file = os.path.join(bad_out, *bad["items"][0]["shard_audio_relpath"].split("/"))
    with open(bad_file, "ab") as f: f.write(b"tampered")
    try:
        fleurs.validate_pending(bad_work, bad_out, log=lambda *a: None)
        raise AssertionError("tampered audio must fail validation")
    except SystemExit as e:
        assert "checksum mismatch" in str(e)
    # Legacy records remain available but are excluded from the verified manifest.
    legacy_work = os.path.join(tmp, "legacy_work"); legacy_fleurs = os.path.join(legacy_work, "fleurs")
    os.makedirs(legacy_fleurs)
    with open(os.path.join(legacy_fleurs, "manifest.jsonl"), "w", encoding="utf-8") as f:
        f.write(json.dumps({"id": 7, "split": "train", "gender": "f", "spk": "fleurs_f1", "text": "legacy"}) + "\n")
    json.dump({"fleurs_f1": [[0.0]]}, open(os.path.join(legacy_fleurs, "speakers.json"), "w"))
    json.dump({"held": ["fleurs_f1"], "train": ["speaker1", "fleurs_m0"]}, open(os.path.join(legacy_work, "state.json"), "w"))
    assert fleurs.migrate_legacy_state(legacy_work, log=lambda *a: None) == 1
    legacy = json.loads(open(os.path.join(legacy_fleurs, "manifest_legacy_unverified.jsonl"), encoding="utf-8").readline())
    assert legacy["pairing_status"] == "legacy_unverified" and "gender" not in legacy and "spk" not in legacy
    assert os.path.getsize(os.path.join(legacy_fleurs, "manifest.jsonl")) == 0
    archived_groups = json.load(open(os.path.join(legacy_fleurs, "speakers_legacy_unverified.json")))
    assert list(archived_groups) == ["legacy_acoustic_group_00"]
    assert not os.path.exists(os.path.join(legacy_fleurs, "speakers.json"))
    st = json.load(open(os.path.join(legacy_work, "state.json")))
    assert st == {"held": [], "train": ["speaker1"]}, st
    # stage 1 reads the shard folder together with another folder
    assert len(stage1.list_files([out, os.path.join(tmp, "missing")])) >= 10
    print("fleurs OK:", {k: len([m for m in mf if m["spk"] == k]) for k in sorted({m["spk"] for m in mf})})


if __name__ == "__main__":
    main()
