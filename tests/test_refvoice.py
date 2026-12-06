"""Reference-voice renderer: the output is cut from the reference recording only, content and melody come from outside."""
import os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from voicelab import audio, refvoice, vocoder, pitch

SR = audio.SR
VOWELS = {
    "ref": {"A": (800, 1450, 2900), "B": (350, 2450, 3250)},
    "tgt": {"A": (580, 1000, 2300), "B": (260, 1750, 2500)},
}


def vowel_signal(voice, pattern, f0, block=0.4, seed=0):
    rng = np.random.default_rng(seed)
    out, labels = [], []
    phase = 0.0
    for k, v in enumerate(pattern):
        n = int(block * SR)
        t = np.arange(n) / SR
        f = f0 * (1.0 + 0.06 * np.sin(2 * np.pi * 1.3 * (t + k * block)))
        ph = phase + 2 * np.pi * np.cumsum(f) / SR
        phase = ph[-1]
        fm = VOWELS[voice][v]
        seg = np.zeros(n)
        for h in range(1, int(4200 / f0)):
            freq = h * f0
            amp = sum(np.exp(-0.5 * ((freq - c) / 180.0) ** 2) for c in fm) + 0.02
            seg += amp * np.cos(h * ph)
        seg *= np.hanning(n) ** 0.3
        out.append(seg + 0.002 * rng.standard_normal(n))
        labels += [v] * int(round(block * SR / audio.HOP))
        out.append(np.zeros(int(0.1 * SR)))
        labels += ["-"] * int(round(0.1 * SR / audio.HOP))
    y = np.concatenate(out)
    return y / np.abs(y).max() * 0.6, labels


def test_reference_voice_speaks_target_content_with_reference_samples():
    rng = np.random.default_rng(3)
    ref, _ = vowel_signal("ref", rng.choice(list("AB"), 60), 220.0)
    pattern = list("ABBAABAB")
    tgt, labels = vowel_signal("tgt", pattern, 120.0, seed=5)
    lm_t, lm_r = audio.log_mel(tgt), audio.log_mel(ref)
    env_t, env_r = refvoice.reference_envelope(lm_t), refvoice.reference_envelope(lm_r)
    neutral = lm_t - env_t
    mean, std = neutral.mean(0), neutral.std(0) + 1e-3
    rv = refvoice.ReferenceVoice(ref, mean, std, envelope=env_r)
    content = (neutral - mean) / std
    n = len(content)
    contour = 200.0 * 2 ** (0.2 * np.sin(np.linspace(0, 6, n)))
    voicing = np.array([l != "-" for l in labels[:n]] + [False] * (n - len(labels)), float)[:n]
    out = rv.render(content, contour, voicing)
    assert len(out) == audio.HOP * (n - 1) and np.isfinite(out).all() and out.std() > 0.05 * ref.std()
    # 1. the requested melody is what is heard
    tt, f0, _ = pitch.track_f0(out, step=vocoder.FRAME_STEP)
    m = min(n, len(f0)); both = (f0[:m] > 0) & (voicing[:m] > 0)
    within = np.mean(np.abs(12 * np.log2(f0[:m][both] / contour[:m][both])) < 1.0)
    assert both.sum() > 40 and within > 0.8, (both.sum(), within)
    # 2. only the reference voice is heard: each output vowel frame is closer to a REFERENCE vowel than to a TARGET vowel
    lo = audio.log_mel(out)
    def template(sig, lab, v):
        l = audio.log_mel(sig); idx = [i for i, x in enumerate(lab[:len(l)]) if x == v]
        return vocoder.smooth_envelope(l[idx].mean(0)[None], 12)[0]
    tmpl_ref = {v: template(vowel_signal("ref", [v] * 4, 220.0)[0], vowel_signal("ref", [v] * 4, 220.0)[1], v) for v in "AB"}
    tmpl_tgt = {v: template(vowel_signal("tgt", [v] * 4, 120.0)[0], vowel_signal("tgt", [v] * 4, 120.0)[1], v) for v in "AB"}
    closer_ref = correct = total = 0
    for i, lab in enumerate(labels[:min(n, len(lo))]):
        if lab == "-" or i + 2 >= len(lo) or i < 2:
            continue
        e = vocoder.smooth_envelope(lo[i][None], 12)[0]
        d_ref = {v: np.abs(e - tmpl_ref[v]).mean() for v in "AB"}
        d_tgt = {v: np.abs(e - tmpl_tgt[v]).mean() for v in "AB"}
        closer_ref += min(d_ref.values()) < min(d_tgt.values())
        correct += min(d_ref, key=d_ref.get) == lab
        total += 1
    assert closer_ref / total > 0.75, closer_ref / total
    # 3. the requested content is heard (which vowel, when), through the reference voice's own vowels
    assert correct / total > 0.75, correct / total
    print("reference voice: melody followed %.0f%%, closer to the reference voice than to the target voice %.0f%%, vowel content kept %.0f%%: True"
          % (100 * within, 100 * closer_ref / total, 100 * correct / total))


def test_selection_prefers_consecutive_reference_frames_and_matching_voicing():
    rng = np.random.default_rng(1)
    ref, _ = vowel_signal("ref", rng.choice(list("AB"), 30), 220.0)
    lm = audio.log_mel(ref); env = refvoice.reference_envelope(lm)
    neutral = lm - env; mean, std = neutral.mean(0), neutral.std(0) + 1e-3
    rv = refvoice.ReferenceVoice(ref, mean, std, envelope=env)
    content = ((neutral - mean) / std)[40:140]
    voicing = rv.voiced[40:140].astype(float)
    path, dist = rv.select(content, voicing)
    assert np.mean(rv.voiced[path] == voicing.astype(bool)) > 0.95
    assert np.mean(np.diff(path) == 1) > 0.5
    print("unit selection keeps voicing class and mostly consecutive reference frames: True")


def test_short_reference_is_rejected_or_warned():
    y = np.random.default_rng(0).standard_normal(SR * 3) * 0.1
    rv = refvoice.ReferenceVoice(y, np.zeros(64), np.ones(64))
    assert rv.coverage_warning() is not None
    try:
        refvoice.ReferenceVoice(y[:SR], np.zeros(64), np.ones(64)); raise AssertionError("one second must be rejected")
    except ValueError:
        pass
    print("short reference warned / too-short rejected: True")


if __name__ == "__main__":
    test_selection_prefers_consecutive_reference_frames_and_matching_voicing()
    test_reference_voice_speaks_target_content_with_reference_samples()
    test_short_reference_is_rejected_or_warned()
    print("REFVOICE TESTS PASSED")
