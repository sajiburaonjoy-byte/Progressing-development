"""Bengali text front-end, sentence model for melody, evaluation harness and provenance."""
import os, sys, json, tempfile
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from voicelab import bntext, text, prosody_net, evalmetrics, provenance, audio, roles


def test_numbers_money_and_sentences_are_spoken_words():
    assert bntext.normalize_text("আমাদের কাছে ১০ টাকা আছে") == "আমাদের কাছে দশ টাকা আছে"
    assert bntext.normalize_text("৳৫০০") == "পাঁচশো টাকা"
    assert bntext.normalize_text("১,২৫,০০০ টাকা") == "এক লাখ পঁচিশ হাজার টাকা"
    assert bntext.normalize_text("৩.৫ কেজি") == "তিন দশমিক পাঁচ কেজি"
    assert bntext.number_words(2026) == "দুই হাজার ছাব্বিশ" and bntext.number_words(100) == "একশো"
    assert text.normalize("আমার ১০ টাকা") == "আমার দশ টাকা"
    assert bntext.sentences("আমাদের কাছে ১০ টাকা আছে। তুমি কোথায় যাচ্ছ? ঠিক আছে!") == ["আমাদের কাছে দশ টাকা আছে।", "তুমি কোথায় যাচ্ছ?", "ঠিক আছে!"]
    print("numbers, money, sentences are spoken words and the text front-end uses them: True")


def test_prosody_net_learns_sentence_context_melody():
    r = np.random.default_rng(0); K, N, n = 20, 500, 40
    ids = r.integers(0, K, (N, n)); base = np.sin(ids * 0.7) * 2
    ctx = np.stack([base[:, max(0, j - 3):j + 1].mean(1) for j in range(n)], 1)
    st = ctx + 0.2 * r.normal(size=(N, n)); vo = (np.abs(np.sin(ids * 1.3)) > 0.2).astype(float); en = np.cos(ids * 0.5)
    net = prosody_net.ProsodyNet(K)
    net.fit(ids[:400], st[:400], vo[:400], en[:400], steps=500, log=lambda *a: None)
    ev = net.evaluate(ids[400:], st[400:], vo[400:], en[400:])
    assert ev["melody_correlation"] > 0.8 and ev["voiced_accuracy"] > 0.95, ev
    with tempfile.TemporaryDirectory() as t:
        net.save(os.path.join(t, "p.npz")); again = prosody_net.ProsodyNet.load(os.path.join(t, "p.npz"))
        assert np.allclose(net.predict(ids[400])[0], again.predict(ids[400])[0])
    print("prosody net learns context melody (corr %.2f) and reloads exactly: True" % ev["melody_correlation"])


def _voice(f0, formants, seconds=24, seed=0):
    r = np.random.default_rng(seed); sr = audio.SR; t = np.arange(int(seconds * sr)) / sr
    f = f0 * (1 + 0.1 * np.sin(2 * np.pi * 0.7 * t)); ph = 2 * np.pi * np.cumsum(f) / sr
    y = np.zeros_like(t)
    for h in range(1, int(4000 / f0)):
        y += sum(np.exp(-0.5 * ((h * f0 - c) / 200.0) ** 2) for c in formants) * np.cos(h * ph)
    y *= (0.55 + 0.45 * np.sin(2 * np.pi * 3.0 * t)) ** 2
    return y / np.abs(y).max() * 0.5 + 0.002 * r.standard_normal(len(t))


def test_evaluation_harness_and_provenance():
    from scipy.io import wavfile
    fem = _voice(220, (850, 1500, 2900), seed=1); mal = _voice(120, (600, 1050, 2400), seed=2)
    with tempfile.TemporaryDirectory() as t:
        sd = os.path.join(t, "samples"); os.makedirs(sd)
        w = lambda n, y: wavfile.write(os.path.join(sd, n), audio.SR, (y * 32767).astype(np.int16))
        w("unseenW1_speaker4_00_unseen_original.wav", mal[:64000])
        w("unseenW1_speaker4_R-speakerF_12_unseen_words_in_reference_voice.wav", _voice(180, (850, 1500, 2900), 4, seed=5))
        w("unseenW1_speaker4_R-speakerM_12_unseen_words_in_reference_voice.wav", _voice(125, (600, 1050, 2400), 4, seed=6))
        refs = {}
        for name, y in (("speakerF", fem), ("speakerM", mal)):
            p = os.path.join(t, name + ".wav"); wavfile.write(p, audio.SR, (y * 32767).astype(np.int16)); refs[name] = p
        rep = evalmetrics.evaluate_samples(sd, refs, {"speakerF": "f", "speakerM": "m"})
        a, b = rep["per_reference_and_file_type"]["speakerF/12"], rep["per_reference_and_file_type"]["speakerM/12"]
        assert a["reads_as_reference_gender"] and b["reads_as_reference_gender"], rep
        assert a["probe_female_probability"] > 0.5 > b["probe_female_probability"]
        info = provenance.write_manifest(sd, references=refs)
        assert len(info["files"]) == 3 and info["pipeline_generation"] and "AI-generated" in info["notice"]
        assert json.load(open(os.path.join(sd, "PROVENANCE.json")))["files"]
    print("evaluation harness reads the female/male reference gender of outputs; provenance lists hashes: True")


def test_extra_training_roots_are_found():
    with tempfile.TemporaryDirectory() as t:
        for d in ("fleurs_m0", "fleurs_f0", "fleurs_f1"):
            os.makedirs(os.path.join(t, "data", "_stream", d))
        r = {"train": ["a"], "unseen": ["b"], "reference": ["a"], "excluded": [], "extra_train_roots": ["data/_stream"], "genders": {}}
        assert roles.extra_speakers(r, t) == ["fleurs_f0", "fleurs_f1", "fleurs_m0"]
        assert roles.extra_speakers(dict(r, extra_train_roots=["data/none"]), t) == []
    print("extra training voices (FLEURS pseudo-speakers) are discovered: True")


if __name__ == "__main__":
    test_numbers_money_and_sentences_are_spoken_words()
    test_prosody_net_learns_sentence_context_melody()
    test_evaluation_harness_and_provenance()
    test_extra_training_roots_are_found()
    print("MODULE TESTS PASSED")
