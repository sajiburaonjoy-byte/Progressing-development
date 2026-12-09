import os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from voicelab import audio, musicguard, refvoice

SR = audio.SR


def speech_like(seconds, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(int(seconds * SR)) / SR
    f = 140 * 2 ** (0.35 * np.sin(2 * np.pi * 0.9 * t) + 0.15 * np.sin(2 * np.pi * 2.3 * t + seed))
    ph = 2 * np.pi * np.cumsum(f) / SR
    y = sum(np.cos(h * ph) / h for h in range(1, 25)) * (0.5 + 0.5 * np.sin(2 * np.pi * 4.0 * t)) ** 2
    return y / np.abs(y).max() * 0.5 + 0.003 * rng.standard_normal(len(t))


def chord(seconds):
    t = np.arange(int(seconds * SR)) / SR
    y = sum(np.cos(2 * np.pi * f * t) / (1 + 0.3 * i) for i, f in enumerate([110, 220, 277, 330, 440, 554, 660, 880, 1110, 1320, 1760]))
    hits = np.zeros_like(t); hits[::int(0.5 * SR)] = 1
    return y / np.abs(y).max() * 0.5 + np.convolve(hits, np.hanning(60), "same") * 0.2


def test_music_stretch_is_found_and_speech_is_not():
    y = np.concatenate([speech_like(3.0), chord(3.0), speech_like(3.0, 1)])
    m = musicguard.music_frame_mask(y)
    fps = SR / audio.HOP
    assert m[int(3.4 * fps):int(5.6 * fps)].mean() > 0.9, m[int(3.4 * fps):int(5.6 * fps)].mean()
    assert m[:int(2.4 * fps)].mean() < 0.02 and m[int(6.8 * fps):].mean() < 0.05
    print("music stretch found (%.0f%% of it) and speech left alone: True" % (100 * m[int(3.4 * fps):int(5.6 * fps)].mean()))


def test_short_steady_vowel_is_not_music():
    y = np.concatenate([speech_like(2.0), 0.5 * np.cos(2 * np.pi * 180 * np.arange(int(1.0 * SR)) / SR) + 0.0, speech_like(2.0, 3)])
    assert musicguard.music_frame_mask(y).mean() < 0.05
    print("a 1 s steady vowel-like tone is not flagged: True")


def test_vocal_tract_warp_roundtrip_and_pitch_rule():
    x = np.random.default_rng(0).normal(size=(5, 64))
    x = np.cumsum(x, 1) * 0.1
    back = refvoice.warp_log_mel(refvoice.warp_log_mel(x, 1.2), 1 / 1.2)
    assert np.abs(back[:, 10:50] - x[:, 10:50]).mean() < 0.15
    assert 1.12 < refvoice.warp_from_pitch(232, 148) < 1.22
    assert abs(refvoice.warp_from_pitch(150, 150) - 1.0) < 1e-9
    assert refvoice.warp_from_pitch(100, 300) >= 0.85 and refvoice.warp_from_pitch(400, 90) <= 1.25
    print("vocal-tract warp: round trip ok, pitch rule male->female %.2f, same voice 1.00, clipped: True" % refvoice.warp_from_pitch(232, 148))


if __name__ == "__main__":
    test_music_stretch_is_found_and_speech_is_not()
    test_short_steady_vowel_is_not_music()
    test_vocal_tract_warp_roundtrip_and_pitch_rule()
    print("MUSICGUARD TESTS PASSED")
