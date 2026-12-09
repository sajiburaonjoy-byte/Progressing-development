"""FLEURS file discovery and the tarball fallback (the first real run failed with HTTP 404 on a guessed parquet path)."""
import io, os, sys, tarfile, tempfile, json
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from scipy.io import wavfile
from voicelab import fleurs, audio


def voice(f0, seconds=3.0, seed=0):
    r = np.random.default_rng(seed); t = np.arange(int(seconds * 16000)) / 16000
    ph = 2 * np.pi * np.cumsum(f0 * (1 + 0.05 * np.sin(2 * np.pi * 0.8 * t))) / 16000
    y = sum(np.exp(-0.3 * h) * np.cos(h * ph) for h in range(1, 20)) * (0.6 + 0.4 * np.sin(2 * np.pi * 3 * t)) ** 2
    return (y / np.abs(y).max() * 0.5 + 0.002 * r.standard_normal(len(t)))


def wav_bytes(y):
    b = io.BytesIO(); wavfile.write(b, 16000, (y * 32767).astype(np.int16)); return b.getvalue()


def test_choose_finds_the_files_whatever_their_names():
    main_parquet = {"main": ["README.md", "bn_in/train-00000-of-00001.parquet", "bn_in/validation-00000-of-00001.parquet"]}
    assert fleurs.choose(main_parquet, "train")["files"] == ["bn_in/train-00000-of-00001.parquet"]
    converted = {"main": ["fleurs.py", "data/bn_in/audio/train.tar.gz", "data/bn_in/train.tsv"],
                 "refs/convert/parquet": ["bn_in/train/0000.parquet", "bn_in/train/0001.parquet", "bn_in/validation/0000.parquet", "hi_in/train/0000.parquet"]}
    plan = fleurs.choose(converted, "train")
    assert plan["kind"] == "parquet" and plan["revision"] == "refs/convert/parquet" and plan["files"] == ["bn_in/train/0000.parquet", "bn_in/train/0001.parquet"]
    tar_only = {"main": ["data/bn_in/audio/train.tar.gz", "data/bn_in/audio/dev.tar.gz", "data/bn_in/train.tsv", "data/bn_in/dev.tsv", "data/hi_in/audio/train.tar.gz"]}
    plan = fleurs.choose(tar_only, "train")
    assert plan == {"kind": "tar", "revision": "main", "tar": "data/bn_in/audio/train.tar.gz", "tsv": "data/bn_in/train.tsv", "split_in_path": False}
    assert fleurs.choose(tar_only, "validation")["tar"].endswith("dev.tar.gz")
    assert fleurs.choose({"main": ["data/hi_in/audio/train.tar.gz"]}, "train") is None
    print("file discovery: parquet on main, converted parquet shards, tar.gz + tsv, and 'nothing found': True")


def test_tar_source_streams_in_chunks_with_gender_from_tsv_or_pitch():
    with tempfile.TemporaryDirectory() as t:
        tar_path, tsv = os.path.join(t, "train.tar.gz"), []
        with tarfile.open(tar_path, "w:gz") as tar:
            for i in range(24):
                male = i % 2 == 0
                data = wav_bytes(voice(115 if male else 215, seed=i)); name = f"train/utt{i:03d}.wav"
                ti = tarfile.TarInfo(name); ti.size = len(data); tar.addfile(ti, io.BytesIO(data))
                if i < 12:
                    tsv.append(f"{i}\tutt{i:03d}.wav\traw{i}\ttext{i}\ttok\t48000\t{'MALE' if male else 'FEMALE'}")
        meta = fleurs.parse_tsv("\n".join(tsv))
        assert meta["utt001.wav"]["gender"] == "female" and meta["utt000.wav"]["id"] == 0
        src = fleurs.TarSource(lambda: open(tar_path, "rb"), meta, "train", chunk=6)
        assert src.sizes == [6, 6]
        g1 = list(src.rows(1))
        assert [r["id"] for r in g1] == [6, 7, 8, 9, 10, 11] and g1[1]["gender"] == "female"
        again = list(src.rows(0))
        assert len(again) == 6 and again[0]["audio"]["bytes"][:4] == b"RIFF"
        src2 = fleurs.TarSource(lambda: open(tar_path, "rb"), {}, "train", chunk=8)
        work, out = os.path.join(t, "work"), os.path.join(t, "stream")
        pend = fleurs.fetch(src2, "train", 20, out, work, log=lambda *a: None)
        genders = {i["gender"] for i in pend["items"]}
        assert genders == {"m", "f"}, genders
        assert all(os.path.isdir(os.path.join(out, d)) for d in {i["spk"] for i in pend["items"]})
        f_items = [i for i in pend["items"] if i["gender"] == "f"]
        assert all(i["spk"].startswith("fleurs_f") for i in f_items)
        fleurs.commit(work, 5, log=lambda *a: None)
        cur = json.load(open(os.path.join(work, "fleurs", "cursor.json")))
        assert cur["train"]["pos"] >= 3
        try:
            fleurs.fetch(src2, "train", 8, out, work, log=lambda *a: None)
            raise AssertionError("an exhausted tarball must say so")
        except SystemExit as e:
            assert "used up" in str(e)
        fleurs.commit(work, 0, log=lambda *a: None)
        cur = json.load(open(os.path.join(work, "fleurs", "cursor.json")))
        assert cur["train"]["pos"] == 0 and cur["train"]["epoch"] == 1
        pend3 = fleurs.fetch(src2, "train", 8, out, work, log=lambda *a: None)
        assert pend3["items"][0]["id"] == pend["items"][0]["id"]
    print("tar source streams in order, takes gender from the tsv or from the pitch, shards continue where the cursor stopped: True")


def test_open_source_failure_is_explained():
    listings = {"main": ["README.md", "data/hi_in/audio/train.tar.gz", "bn_in_readme.txt"]}
    old = fleurs.GOOGLE_STORAGE
    fleurs.GOOGLE_STORAGE = "http://127.0.0.1:9/{config}.tar.gz"
    try:
        fleurs.open_source("train", None, listings=listings, log=lambda *a: None)
        raise AssertionError("must fail")
    except SystemExit as e:
        msg = str(e)
        assert "FLEURS could not be opened" in msg and "google storage" in msg and "bn_in_readme.txt" in msg, msg
    finally:
        fleurs.GOOGLE_STORAGE = old
    print("when nothing works the error names every attempt and lists the Hub files that mention bn: True")


if __name__ == "__main__":
    test_choose_finds_the_files_whatever_their_names()
    test_tar_source_streams_in_chunks_with_gender_from_tsv_or_pitch()
    test_open_source_failure_is_explained()
    print("FLEURS SOURCE TESTS PASSED")
