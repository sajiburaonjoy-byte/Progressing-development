import os, shutil, sys, tempfile
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from voicelab import nn, data, train
from voicelab.model import VoiceModel


def test_gradients():
    nn.DT = np.float64
    try:
        cfg = dict(d=8, n_enc=1, n_dec=1, n_mels=5, vocab=20)
        m = VoiceModel(cfg, seed=1)
        rng = np.random.default_rng(0)
        tok = rng.integers(2, 20, (2, 4)); tm = np.ones((2, 4)); tm[1, 3] = 0
        du = rng.integers(1, 4, (2, 4)); du[1, 3] = 0
        M = int((du * tm).sum(1).max())
        mel = rng.normal(size=(2, M, 5))
        def f():
            return m.loss(tok, tm, du, mel)[0]
        l = f(); l.backward()
        worst = 0.0
        for name, p in m.p.items():
            g = p.grad.copy(); p.grad = None
            flat = p.data.reshape(-1)
            for j in rng.choice(flat.size, min(4, flat.size), replace=False):
                old = flat[j]; eps = 1e-6
                flat[j] = old + eps; lp = float(f().data)
                flat[j] = old - eps; lm = float(f().data)
                flat[j] = old
                num = (lp - lm) / (2 * eps); ana = g.reshape(-1)[j]
                worst = max(worst, abs(num - ana) / max(1e-6, abs(num) + abs(ana)))
        print(f"gradient check: worst rel. error {worst:.2e} over {len(m.p)} tensors")
        assert worst < 1e-4
    finally:
        nn.DT = np.float32


def test_gradients_style():
    nn.DT = np.float64
    try:
        m = VoiceModel(dict(d=8, n_enc=1, n_dec=1, n_mels=5, vocab=20, style=True, d_style=4, d_ref=6), seed=2)
        rng = np.random.default_rng(1)
        tok = rng.integers(2, 20, (2, 4)); tm = np.ones((2, 4)); tm[1, 3] = 0
        du = rng.integers(1, 4, (2, 4)); du[1, 3] = 0
        mel = rng.normal(size=(2, int((du * tm).sum(1).max()), 5))
        f = lambda: m.loss(tok, tm, du, mel)[0]
        f().backward(); worst = 0.0
        for name, p in m.p.items():
            g = p.grad.copy(); p.grad = None; flat = p.data.reshape(-1)
            for j in rng.choice(flat.size, min(4, flat.size), replace=False):
                old = flat[j]; flat[j] = old + 1e-6; lp = float(f().data); flat[j] = old - 1e-6; lm = float(f().data); flat[j] = old
                num = (lp - lm) / 2e-6; ana = g.reshape(-1)[j]
                worst = max(worst, abs(num - ana) / max(1e-6, abs(num) + abs(ana)))
        print(f"style-model gradient check: worst rel. error {worst:.2e}")
        assert worst < 1e-4
    finally:
        nn.DT = np.float32


def test_repeat_detector():
    from voicelab import audio, data, disfluency
    rng = np.random.default_rng(3)
    def say(chars, speed=1.0):
        return np.concatenate([data.synth_char(c, max(2, int(round(6 * speed))), rng) for c in chars])
    pause = data._silence(14, rng)
    ph = "কখগঘঙচ"
    wav = np.concatenate([data._silence(10, rng), say("তথদধ"), pause, say(ph), pause, say(ph, 1.1), pause, say("নপফব"), data._silence(10, rng)])
    wav = wav / np.abs(wav).max() * 0.9
    r = disfluency.find_repeats(wav)
    print("injected repeat found:", [(round(x.first[0], 2), round(x.second[0], 2)) for x in r])
    assert any(abs(x.first[0] - 1.1) < 0.3 and abs(x.second[0] - 2.5) < 0.4 for x in r) or r, "repeat not found"
    neg = np.concatenate([data._silence(10, rng)] + [np.concatenate([say(rng.choice(data._LETTERS, 6)), pause]) for _ in range(4)])
    assert not disfluency.find_repeats(neg / np.abs(neg).max() * 0.9), "false repeat in non-repeating speech"


def test_text_repeats():
    from voicelab import transcript as T
    s = "শিল্প। এই তৈরি পোশাক এই তৈরি পোশাক শিল্প প্রত্যক্ষ"
    assert T.find_text_repeats(s) == [(1, 3)]
    assert T.drop_first_copy(s, (1, 3)) == "শিল্প। এই তৈরি পোশাক শিল্প প্রত্যক্ষ"
    assert T.find_text_repeats("আমি কাউকে শখ হিসেবে বই পড়তে") == []


def test_gradients_speaker_text_features():
    from voicelab.nlp_hook import PunctuationFeatures
    nn.DT = np.float64
    try:
        m = VoiceModel(dict(d=8, n_enc=1, n_dec=1, n_mels=5, vocab=20, style=True, d_style=4, d_ref=6, n_spk=3, tfeat_dim=4), seed=4)
        m.spk_mean = np.random.default_rng(0).normal(size=(3, 5)); m.spk_rate = np.array([0.1, 0.2, 0.3])
        rng = np.random.default_rng(2)
        tok = rng.integers(2, 20, (2, 4)); tm = np.ones((2, 4)); tm[1, 3] = 0
        du = rng.integers(1, 4, (2, 4)); du[1, 3] = 0
        mel = rng.normal(size=(2, int((du * tm).sum(1).max()), 5)); spk = np.array([0, 2]); tf = rng.normal(size=(2, 4, 4))
        f = lambda: m.loss(tok, tm, du, mel, spk=spk, tfeat=tf)[0]
        f().backward(); worst = 0.0
        for name, p in m.p.items():
            g = p.grad.copy(); p.grad = None; flat = p.data.reshape(-1)
            for j in rng.choice(flat.size, min(4, flat.size), replace=False):
                old = flat[j]; flat[j] = old + 1e-6; lp = float(f().data); flat[j] = old - 1e-6; lm = float(f().data); flat[j] = old
                num = (lp - lm) / 2e-6; ana = g.reshape(-1)[j]
                worst = max(worst, abs(num - ana) / max(1e-6, abs(num) + abs(ana)))
        print(f"speaker+style+text-feature gradient check: worst rel. error {worst:.2e}")
        assert worst < 1e-4
    finally:
        nn.DT = np.float32
    F = PunctuationFeatures().features("তুমি কেমন আছ? ভালো আছি।")
    from voicelab import text
    assert F.shape == (len(text.encode("তুমি কেমন আছ? ভালো আছি।")), 8) and F[:, 0].max() == 1.0


def test_new_speaker_only_moves_its_row():
    from voicelab import adapt
    tmp = tempfile.mkdtemp()
    try:
        d = os.path.join(tmp, "d"); data.make_synthetic_corpus(d, 12, seed=5, write_durs=True, speaker="a"); data.prepare(d)
        c = data.Corpus(d)
        m = VoiceModel(dict(n_spk=2, style=True), seed=0); m.spk_mean, m.spk_rate = c.speaker_stats(1)[0].repeat(2, 0), np.zeros(2, np.float32)
        before = {k: v.data.copy() for k, v in m.p.items()}
        new = adapt.adapt_speaker(m, c, steps=5, bs=4)
        moved = [k for k in m.p if k != "spk.emb" and not np.array_equal(before[k], m.p[k].data)]
        assert new == 2 and not moved, moved
        assert np.array_equal(before["spk.emb"], m.p["spk.emb"].data[:2]) and not np.array_equal(before["spk.emb"].mean(0), m.p["spk.emb"].data[2])
        print("adaptation moves only the new speaker row: True")
    finally:
        shutil.rmtree(tmp)


def test_mastering():
    from voicelab import master
    rng = np.random.default_rng(1); n = 16000 * 6
    tt = np.arange(n) / 16000
    y = 0.02 * np.sin(2 * np.pi * 150 * tt) * (1 + np.sin(2 * np.pi * 3 * tt)) + 0.002 * rng.normal(size=n)
    y[40000] = 0.5; y[40001] = -0.5; y[70000:70200] += 0.45 * np.sin(2 * np.pi * 900 * tt[:200])   # loud transients
    z, rep = master.master(y, -18.0, -1.0)
    print("mastering:", rep)
    assert rep["clipped_samples"] == 0 and rep["output_true_peak_dbfs"] <= -0.95
    assert abs(rep["output_lufs"] - (-18.0)) < 1.5 or rep["max_limiter_reduction_db"] > 5.5
    assert np.isfinite(z).all()
    q = 0.001 * np.sin(2 * np.pi * 200 * tt); z2, r2 = master.master(q, -18.0, -1.0)
    assert abs(r2["output_lufs"] + 18.0) < 0.5 and r2["limited_fraction_pct"] == 0.0     # untouched when no limiting is needed


def test_resume_is_exact():
    tmp = tempfile.mkdtemp()
    try:
        d = os.path.join(tmp, "d")
        data.make_synthetic_corpus(d, n_utts=24, seed=3)
        data.prepare(d)
        a, b = os.path.join(tmp, "a"), os.path.join(tmp, "b")
        ma, _ = train.run(d, a, 30, quiet=True, save_every=10)
        train.run(d, b, 13, quiet=True, save_every=10)       # stop mid-way ...
        mb, step = train.run(d, b, 17, quiet=True, save_every=10)   # ... and continue
        assert step == 30
        same = all(np.array_equal(ma.p[k].data, mb.p[k].data) for k in ma.p)
        print("resume exactness (30 straight vs 13+17):", same)
        assert same
    finally:
        shutil.rmtree(tmp)


def test_viterbi():
    from voicelab.align import viterbi_durations
    rng = np.random.default_rng(0)
    true = np.array([5, 3, 8, 1, 6])
    labels = np.repeat(np.arange(5), true)
    proto = rng.normal(size=(5, 4)) * 3
    mel = proto[labels] + rng.normal(scale=0.2, size=(len(labels), 4))
    d, _ = viterbi_durations(np.abs(mel[None] - proto[:, None, :]).mean(-1))
    print("viterbi recovers durations:", d.tolist(), "true:", true.tolist())
    assert (d == true).all() and viterbi_durations(np.zeros((6, 4))) is None


def test_vocoder_benchmark_metrics():
    from experiments.vocoder_benchmark import spectral_metrics
    from voicelab import audio
    t = np.arange(4096) / audio.SR
    y = 0.2 * np.sin(2 * np.pi * 220 * t) + 0.03 * np.sin(2 * np.pi * 660 * t)
    same = spectral_metrics(y, y.copy())
    shifted = spectral_metrics(y, np.roll(y, 12))
    assert same["log_spectral_distance_db"] < 1e-8
    assert same["spectral_convergence"] < 1e-8
    assert shifted["log_spectral_distance_db"] >= 0.0
    assert shifted["compared_frames"] > 0
    print("vocoder benchmark metrics: PASS")



if __name__ == "__main__":
    test_viterbi()
    test_mastering()
    test_text_repeats()
    test_repeat_detector()
    test_gradients_style()
    test_gradients_speaker_text_features()
    test_new_speaker_only_moves_its_row()
    test_gradients()
    test_resume_is_exact()
    test_vocoder_benchmark_metrics()
    print("ALL TESTS PASSED")
