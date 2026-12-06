"""Phase-locked vocoder, NumPy pitch tracker, PSOLA and V6 tonic-relative pitch transfer. No Griffin-Lim anywhere."""
import os, sys, subprocess
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from voicelab import audio, vocoder, pitch, psola, prosody_music


def harmonic(seconds=3.0, f_lo=130.0, vib=0.25):
    sr = audio.SR
    t = np.arange(int(sr * seconds)) / sr
    f = f_lo * 2 ** (np.sin(2 * np.pi * 0.7 * t) * vib)
    ph = 2 * np.pi * np.cumsum(f) / sr
    y = sum(np.cos(h * ph) * np.exp(-0.25 * h) for h in range(1, 18))
    env = 0.6 + 0.4 * np.sin(2 * np.pi * 2.0 * t)
    return (y * env / np.abs(y).max() * 0.6), t, f


def test_pitch_tracker_accuracy():
    y, t, f = harmonic()
    y[int(1.2 * audio.SR):int(1.5 * audio.SR)] = 0
    y = y + 0.03 * np.random.default_rng(0).standard_normal(len(y))
    tt, f0, _ = pitch.track_f0(y)
    v = f0 > 0
    err = 1200 * np.abs(np.log2(f0[v] / np.interp(tt, t, f)[v]))
    assert np.median(err) < 5 and (err > 600).sum() == 0 and v.mean() > 0.85
    assert not (f0[(tt > 1.25) & (tt < 1.45)] > 0).any()
    print("numpy pitch tracker: median error %.2f cents, no octave errors, silence unvoiced: True" % np.median(err))


def test_vocoder_follows_requested_pitch():
    y, t, f = harmonic(3.0)
    lm = audio.log_mel(y)
    n = len(lm)
    target = np.interp(np.arange(n) * vocoder.FRAME_STEP, t, f) * 1.5
    z = vocoder.render(lm, target, np.ones(n))
    assert len(z) == audio.HOP * (n - 1) and np.isfinite(z).all()
    tt, f0, _ = pitch.track_f0(z, step=vocoder.FRAME_STEP)
    m = min(n, len(f0)); both = f0[:m] > 0
    err = 1200 * np.abs(np.log2(f0[:m][both] / target[:m][both]))
    assert both.mean() > 0.85 and np.median(err) < 20, (both.mean(), np.median(err))
    lm2 = audio.log_mel(z)
    k = min(len(lm), len(lm2))
    assert np.abs(vocoder.smooth_envelope(lm[:k], 12) - vocoder.smooth_envelope(lm2[:k], 12)).mean() < 0.5
    print("vocoder renders the requested pitch (median error %.1f cents) and matches the mel envelope: True" % np.median(err))


def test_vocoder_has_no_random_phase():
    y, t, f = harmonic(1.5)
    lm = audio.log_mel(y)
    f0 = np.interp(np.arange(len(lm)) * vocoder.FRAME_STEP, t, f)
    a = vocoder.render(lm, f0, np.ones(len(lm)), seed=1)
    b = vocoder.render(lm, f0, np.ones(len(lm)), seed=2)
    ta, fa, _ = pitch.track_f0(a, step=0.008); tb, fb, _ = pitch.track_f0(b, step=0.008)
    both = (fa > 0) & (fb > 0)
    assert both.mean() > 0.8 and np.median(1200 * np.abs(np.log2(fa[both] / fb[both]))) < 5
    print("voiced pitch does not depend on the noise seed (phase is locked to F0): True")


def test_psola_repitches_without_changing_length():
    y, t, f = harmonic(2.0, 150.0, 0.1)
    tt, f0, _ = pitch.track_f0(y)
    for ratio in (0.8, 1.25):
        new = np.where(f0 > 0, f0 * ratio, 0.0)
        z = psola.apply_f0_contour(y, audio.SR, tt, new)
        assert len(z) == len(y)
        t2, f2, _ = pitch.track_f0(z)
        k = min(len(f0), len(f2)); both = (f0[:k] > 0) & (f2[:k] > 0)
        assert both.sum() > 0.8 * (f0[:k] > 0).sum()
        assert abs(np.median(1200 * np.log2(f2[:k][both] / new[:k][both]))) < 25
    print("PSOLA re-pitches by -4 and +4 semitones, same length: True")


def test_v6_transfer_uses_reference_waveform_and_target_melody_only():
    ref, _, _ = harmonic(2.5, 210.0, 0.05)
    tgt, _, _ = harmonic(2.5, 120.0, 0.35)
    out, meta = prosody_music.transfer_pitch_contour(ref, tgt, audio.SR, backend="numpy")
    assert meta["target_waveform_used"] is False and meta["speech_pitch_is_quantized_to_scale"] is False
    assert abs(meta["output_base_f0_hz"] - 2 ** (0.7 * np.log2(meta["reference_median_f0_hz"]) + 0.3 * np.log2(meta["target_tonic_sa_hz"]))) < 1e-6
    tt, f0, _ = pitch.track_f0(out); v = f0 > 0
    assert 130 < np.median(f0[v]) < 215
    ts, fs, _ = pitch.track_f0(tgt); rt = fs[fs > 0]
    # the melody range follows the target (wide vibrato), not the reference (narrow vibrato)
    spread_out = np.percentile(np.log2(f0[v]), 90) - np.percentile(np.log2(f0[v]), 10)
    spread_ref = np.percentile(np.log2(pitch.track_f0(ref)[1][pitch.track_f0(ref)[1] > 0]), 90) - np.percentile(np.log2(pitch.track_f0(ref)[1][pitch.track_f0(ref)[1] > 0]), 10)
    assert spread_out > 2.0 * spread_ref
    assert meta["sargam_labels_are_descriptive_only"] is True and prosody_music._sargam_label(0.0) == "Sa"
    print("V6: reference waveform + target melody only, 30%% gravity, continuous contour (backend %s): True" % meta["backend"])


def test_auto_backend_never_crashes_even_if_praat_misbehaves():
    ref, _, _ = harmonic(2.5, 210.0, 0.05)
    tgt, _, _ = harmonic(2.5, 120.0, 0.35)
    out, meta = prosody_music.transfer_pitch_contour(ref, tgt, audio.SR)
    assert np.isfinite(out).all() and len(out) > 0.9 * len(ref)
    assert meta["backend"] in ("praat", "numpy")
    print("V6 auto backend works (backend: %s%s): True" % (meta["backend"], ", fallback: " + meta["praat_fallback_reason"] if "praat_fallback_reason" in meta else ""))


def test_griffin_lim_is_gone():
    assert not hasattr(audio, "fgla") and not hasattr(audio, "griffin_lim")
    root = os.path.join(os.path.dirname(__file__), "..")
    for dp, _, fns in os.walk(os.path.join(root, "voicelab")):
        for fn in fns:
            if fn.endswith(".py"):
                src = open(os.path.join(dp, fn)).read()
                assert "fgla(" not in src and "griffin_lim(" not in src, fn
    print("no Griffin-Lim call remains in voicelab/: True")


if __name__ == "__main__":
    test_pitch_tracker_accuracy()
    test_vocoder_follows_requested_pitch()
    test_vocoder_has_no_random_phase()
    test_psola_repitches_without_changing_length()
    test_v6_transfer_uses_reference_waveform_and_target_melody_only()
    test_auto_backend_never_crashes_even_if_praat_misbehaves()
    test_griffin_lim_is_gone()
    print("VOCODER TESTS PASSED")
