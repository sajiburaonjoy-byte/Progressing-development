"""NumPy TD-PSOLA: change a recording's F0 contour while keeping its own waveform shape (vocal-tract resonances)."""
import numpy as np
from .pitch import track_f0, fill_unvoiced

UNVOICED_PERIOD = 0.008


def pitch_marks(y, sr, times, f0):
    """Analysis marks (sample index, local period in s, voiced flag): one per glottal cycle in voiced regions
    (snapped to local waveform peaks), fixed spacing elsewhere."""
    n = len(y)
    marks = []
    t = 0.0
    total = n / sr
    voiced = lambda tt: np.interp(tt, times, (f0 > 0).astype(float)) > 0.5
    f0f = fill_unvoiced(f0)
    while t < total:
        if voiced(t):
            period = 1.0 / float(np.interp(t, times, f0f))
            c = int(round(t * sr))
            half = max(2, int(0.35 * period * sr))
            a, b = max(0, c - half), min(n, c + half + 1)
            if b - a > 2:
                seg = y[a:b]
                c = a + int(np.argmax(np.abs(seg)))
            marks.append((c, period, True))
            t = max(t + 0.5 * period, c / sr + period)
        else:
            marks.append((int(round(t * sr)), UNVOICED_PERIOD, False))
            t += UNVOICED_PERIOD
    out = []
    last = -1
    for c, p, v in marks:
        if c > last:
            out.append((c, p, v))
            last = c
    return (np.array([m[0] for m in out], np.int64), np.array([m[1] for m in out]),
            np.array([m[2] for m in out], bool))


def resynthesize(y, sr, marks, periods, mark_voiced, target_f0_fn, voiced_fn, time_map=None, n_out=None):
    """Overlap-add synthesis from analysis marks of y.

    target_f0_fn(t) -> Hz and voiced_fn(t) -> bool describe the OUTPUT at synthesis time t (seconds).
    time_map(t) -> analysis time in y (seconds); None means the identity map (duration unchanged).
    With a time map the analysis mark is chosen among marks of the same class (voiced / unvoiced), so a voiced output
    period is always built from a voiced cycle of y."""
    n = len(y)
    n_out = n if n_out is None else int(n_out)
    out = np.zeros(n_out + 2048)
    wsum = np.zeros(n_out + 2048)
    marks = np.asarray(marks)
    mark_voiced = np.asarray(mark_voiced, bool)
    classes = {True: np.flatnonzero(mark_voiced), False: np.flatnonzero(~mark_voiced)}
    t = 0.0 if time_map is not None else marks[0] / sr
    total = n_out / sr
    while t < total:
        c_syn = int(round(t * sr))
        want_voiced = bool(voiced_fn(t))
        ta = (time_map(t) if time_map is not None else t) * sr
        pool = classes[want_voiced] if len(classes[want_voiced]) else np.arange(len(marks))
        k = int(pool[np.argmin(np.abs(marks[pool] - ta))])
        per_a = periods[k] * sr
        L = int(max(8, round(per_a)))
        seg_a, seg_b = marks[k] - L, marks[k] + L + 1
        lo, hi = max(0, seg_a), min(n, seg_b)
        seg = np.zeros(2 * L + 1)
        seg[lo - seg_a:hi - seg_a] = y[lo:hi]
        win = np.hanning(2 * L + 3)[1:-1]
        seg = seg - float(np.sum(seg * win) / np.sum(win))
        a, b = c_syn - L, c_syn + L + 1
        if b > 0 and a < len(out):
            sl, sh = max(0, a), min(len(out), b)
            out[sl:sh] += (seg * win)[sl - a:sh - a]
            wsum[sl:sh] += win[sl - a:sh - a]
        if want_voiced:
            period_s = 1.0 / max(40.0, float(target_f0_fn(t)))
        else:
            period_s = UNVOICED_PERIOD
        t += period_s
    live = wsum[:n_out][wsum[:n_out] > 1e-6]
    floor = 0.5 * float(np.median(live)) if len(live) else 1.0
    out = out[:n_out] / np.maximum(wsum[:n_out], floor)
    return out


def apply_f0_contour(y, sr, times, new_f0):
    """Re-pitch y so its voiced frames follow new_f0 (same time grid as `times`; 0 = leave unvoiced). Returns waveform of equal length."""
    y = np.asarray(y, np.float64).reshape(-1)
    t0, f0, _ = track_f0(y, sr, step=float(times[1] - times[0]) if len(times) > 1 else 0.01)
    marks, periods, flags = pitch_marks(y, sr, t0, f0)
    if len(marks) < 3:
        return y.copy()
    voiced_fn = lambda tt: np.interp(tt, t0, (f0 > 0).astype(float)) > 0.5
    new_fill = fill_unvoiced(new_f0)
    target_fn = lambda tt: np.interp(tt, times, new_fill)
    return resynthesize(y, sr, marks, periods, flags, target_fn, voiced_fn)
