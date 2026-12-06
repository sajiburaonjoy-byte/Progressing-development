"""Musical pitch-contour transfer for speech, using Praat PSOLA.

Speech pitch is represented relative to a tonic ("Sa") in semitones.
Sargam labels are descriptive only: speech F0 is continuous and is NOT
quantized to a musical scale. Praat overlap-add resynthesis changes the
reference voice's F0 contour while retaining its vocal-tract resonances.
"""
from __future__ import annotations

import numpy as np

from . import pitch as _np_pitch, psola as _np_psola


SARGAM = (
    "Sa", "komal Re", "Re", "komal Ga", "Ga", "Ma",
    "tivra Ma", "Pa", "komal Dha", "Dha", "komal Ni", "Ni",
)


def _have_praat() -> bool:
    try:
        import parselmouth  # noqa: F401
        return True
    except ImportError:
        return False


def _pitch_track(y: np.ndarray, sr: int, step: float = 0.01, backend: str = "auto"):
    """Praat autocorrelation tracker when available, otherwise the built-in NumPy tracker."""
    if backend == "auto":
        backend = "praat" if _have_praat() else "numpy"
    if backend == "numpy":
        t, f, _ = _np_pitch.track_f0(y, sr, step=step, fmin=65.0, fmax=500.0)
        return np.asarray(t, np.float64), np.asarray(f, np.float64)
    import parselmouth
    sound = parselmouth.Sound(np.asarray(y, dtype=np.float64), sampling_frequency=sr)
    pitch = sound.to_pitch_ac(
        time_step=step, pitch_floor=65.0, pitch_ceiling=500.0,
        silence_threshold=0.03, voicing_threshold=0.45,
    )
    return np.asarray(pitch.xs(), dtype=np.float64), np.asarray(
        pitch.selected_array["frequency"], dtype=np.float64
    )


def _best_voiced_start(y: np.ndarray, sr: int, duration: float, step: float = 0.01, backend: str = "auto"):
    times, f0 = _pitch_track(y, sr, step, backend)
    width = max(1, int(round(duration / step)))
    if len(f0) < width:
        raise ValueError("reference recording is shorter than the requested synthesis window")
    best_score, best = -1.0, 0
    # Search in 100 ms increments to keep the scan inexpensive.
    for start in range(0, len(f0) - width + 1, max(1, int(round(0.10 / step)))):
        seg = f0[start:start + width]
        voiced = float(np.mean(seg > 0))
        if voiced > best_score:
            best_score, best = voiced, start
    if best_score < 0.25:
        raise ValueError("no sufficiently voiced reference segment was found")
    sample_start = int(round(times[best] * sr))
    return sample_start, best_score


def _sargam_label(semitones: float) -> str:
    # Nearest semitone is a readable label only; the numeric contour remains continuous.
    degree = int(np.rint(semitones)) % 12
    octave = int(np.floor((semitones + 6.0) / 12.0))
    return SARGAM[degree] + ("'" if octave > 0 else ("," if octave < 0 else ""))


def _transfer_pitch_contour_impl(
    reference: np.ndarray,
    target: np.ndarray,
    sr: int = 16000,
    reference_start: int | None = None,
    gravity_transfer: float = 0.30,
    contour_gain: float = 0.90,
    backend: str = "auto",
):
    """Apply target speech melody to reference voice without copying target timbre.

    The target F0 median is treated as its tonic/Sa. Its continuous semitone
    deviations from Sa are transferred to the reference. A controlled fraction
    of the target's lower register is retained (gravity_transfer), while the
    reference's spectral/formant identity remains the carrier.
    """
    from scipy.ndimage import gaussian_filter1d

    if backend == "auto":
        backend = "praat" if _have_praat() else "numpy"
    if backend not in ("praat", "numpy"):
        raise ValueError("backend must be auto, praat or numpy")

    ref = np.asarray(reference, dtype=np.float64).reshape(-1)
    tgt = np.asarray(target, dtype=np.float64).reshape(-1)
    if len(ref) < int(sr * 0.5) or len(tgt) < int(sr * 0.5):
        raise ValueError("reference and target segments must each be at least 0.5 seconds")
    if not 0.0 <= gravity_transfer <= 1.0:
        raise ValueError("gravity_transfer must be between 0 and 1")

    duration = min(len(ref), len(tgt)) / float(sr)
    n = int(round(duration * sr))
    ref, tgt = ref[:n], tgt[:n]
    step = 0.01
    tr, fr = _pitch_track(ref, sr, step, backend)
    tt, ft = _pitch_track(tgt, sr, step, backend)
    vr, vt = fr > 0, ft > 0
    if np.count_nonzero(vr) < 10 or np.count_nonzero(vt) < 10:
        raise ValueError("insufficient voiced frames for pitch-contour transfer")

    ref_median = float(np.median(fr[vr]))
    target_median = float(np.median(ft[vt]))

    # Express speech melody as continuous semitone distance from target Sa.
    target_log = np.interp(tr, tt[vt], np.log2(ft[vt]))
    target_log = gaussian_filter1d(target_log, sigma=1.0, mode="nearest")
    target_relative_st = 12.0 * (target_log - np.log2(target_median))

    # Keep the reference register dominant, but retain some lower-register gravity.
    output_base = 2.0 ** (
        (1.0 - gravity_transfer) * np.log2(ref_median)
        + gravity_transfer * np.log2(target_median)
    )
    output_f0 = output_base * np.power(2.0, contour_gain * target_relative_st / 12.0)
    output_f0 = np.clip(output_f0, 85.0, 480.0)

    if backend == "praat":
        import parselmouth
        sound = parselmouth.Sound(ref, sampling_frequency=sr)
        manipulation = parselmouth.praat.call(sound, "To Manipulation", 0.01, 65.0, 500.0)
        tier = parselmouth.praat.call(manipulation, "Extract pitch tier")
        parselmouth.praat.call(tier, "Remove points between", 0.0, duration)
        # Keep the reference's unvoiced consonant regions unvoiced.
        for time, value, is_voiced in zip(tr, output_f0, vr):
            if is_voiced and 0.0 < time < duration:
                parselmouth.praat.call(tier, "Add point", float(time), float(value))
        parselmouth.praat.call([manipulation, tier], "Replace pitch tier")
        rendered = parselmouth.praat.call(manipulation, "Get resynthesis (overlap-add)")
        out = np.asarray(rendered.values[0], dtype=np.float64)
        resynthesis = "Praat PSOLA overlap-add"
    else:
        out = _np_psola.apply_f0_contour(ref, sr, tr, np.where(vr, output_f0, 0.0))
        resynthesis = "NumPy TD-PSOLA overlap-add"

    note_labels = [_sargam_label(float(v)) for v in target_relative_st[::10]]
    meta = {
        "method": "tonic_relative_continuous_f0_transfer_with_psola",
        "target_tonic_sa_hz": target_median,
        "reference_median_f0_hz": ref_median,
        "output_base_f0_hz": float(output_base),
        "output_median_f0_hz": float(np.median(output_f0[vr])),
        "gravity_transfer": float(gravity_transfer),
        "contour_gain": float(contour_gain),
        "speech_pitch_is_quantized_to_scale": False,
        "sargam_labels_are_descriptive_only": True,
        "sargam_contour_preview": note_labels[:24],
        "target_waveform_used": False,
        "target_spectral_envelope_used": False,
        "reference_vocal_tract_and_waveform_used": True,
        "resynthesis": resynthesis,
        "backend": backend,
        "note": "Target F0 contour is transferred; phoneme/content and timing alignment are not transferred by this isolated test."
    }
    return out, meta


def transfer_pitch_contour(reference, target, sr=16000, reference_start=None, gravity_transfer=0.30,
                           contour_gain=0.90, backend="auto"):
    """V6 tonic-relative pitch transfer. backend="auto" uses Praat when installed and falls back to the NumPy
    PSOLA if Praat fails for any reason (the reason is stored in meta["praat_fallback_reason"])."""
    if backend == "auto" and _have_praat():
        try:
            return _transfer_pitch_contour_impl(reference, target, sr, reference_start, gravity_transfer,
                                                contour_gain, "praat")
        except ValueError:
            raise
        except Exception as error:
            out, meta = _transfer_pitch_contour_impl(reference, target, sr, reference_start, gravity_transfer,
                                                     contour_gain, "numpy")
            meta["praat_fallback_reason"] = repr(error)[:200]
            return out, meta
    return _transfer_pitch_contour_impl(reference, target, sr, reference_start, gravity_transfer, contour_gain, backend)
