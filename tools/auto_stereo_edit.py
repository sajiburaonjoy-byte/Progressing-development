"""Automatic effect removal for recordings whose speaker is mono and whose effects are stereo (checked on the recording first!).

  python tools/auto_stereo_edit.py SRC OUT.wav [--thr -30] [--review DIR] [--keep-start]

Every frame (40 ms) with side/mid above thr is an effect frame; effect frames are merged into events (gap <= 0.16 s, 40 ms padding); events shorter than 0.28 s count only when very wide and loud.
Per frame inside an event the stereo mask (bins with much side energy are effect) is applied: where almost nothing is left
that is not periodic and mono (speech is both; effects are wide, even when tonal) is effect only and is cut (silence of the same length, at most 0.3 s per cut run); frames with
speech (and 120 ms around voiced frames) keep the stereo-masked signal with 8 ms cross-fades. Writes a decision list next to OUT and optional before/after excerpts of every mixed event.
"""
import argparse, json, os, subprocess
import numpy as np
from scipy.io import wavfile
from scipy.signal import stft, istft
sys_path = os.path.dirname(os.path.abspath(__file__))
import sys; sys.path.insert(0, sys_path)
from edit_audio import load_stereo, stereo_mask


def events(x, sr, thr, step=0.04, gap=4, pad=1, min_dur=0.28):
    M, S = (x[:, 0] + x[:, 1]) / 2, (x[:, 0] - x[:, 1]) / 2
    h = int(step * sr); n = len(M) // h
    e = lambda a: 10 * np.log10((a[:n * h].reshape(n, h) ** 2).mean(1) + 1e-12)
    em, es = e(M), e(S); idx = np.where((em > -55) & (es - em > thr))[0]; out = []; s = p = None
    for i in idx:
        if s is None: s = p = i
        elif i - p <= gap: p = i
        else: out.append((s, p)); s = p = i
    if s is not None: out.append((s, p))
    keep = []
    for a, b in out:                                   # speech tails/onsets of this room are slightly stereo too: only real effects count
        dur = (b - a + 1) * step; wide = float(np.mean((es - em)[a:b + 1])); loud = float(np.mean(em[a:b + 1]))
        if dur >= min_dur or (dur >= 0.12 and wide > -10 and loud > -40):
            keep.append((a, b))
    return [(max(0, a - pad), min(n, b + 1 + pad)) for a, b in keep], h


def voiced(f, sr, lo_hz=70, hi_hz=450):
    """strength of periodicity (normalised autocorrelation peak) of one frame: voiced speech high, whooshes/noise low"""
    if len(f) < 64:
        return 0.0
    w = f * np.hanning(len(f)); ac = np.fft.irfft(np.abs(np.fft.rfft(w, 2 * len(w))) ** 2)[:len(w)]; ac = ac / (ac[0] + 1e-12)
    return float(ac[int(sr / hi_hz):int(sr / lo_hz)].max())


def run(x, sr, thr=-30.0, keep_start=False, max_cut=0.3):
    M = ((x[:, 0] + x[:, 1]) / 2).astype(np.float64); ev, h = events(x, sr, thr); segs = []; log = []; pos = 0; fade = int(.008 * sr); sil = np.zeros(int(.2 * sr))
    for a, b in ev:
        a0, b0 = a * h, min(b * h, len(M)); lo = max(0, a0 - int(.25 * sr)); hi = min(len(M), b0 + int(.25 * sr))
        mk = stereo_mask(x, sr, lo / sr, hi / sr).astype(np.float64)[:hi - lo]
        mk = np.pad(mk, (0, hi - lo - len(mk)))
        nfr = (b0 - a0) // h; ext = 3; vf = np.zeros(nfr + 2 * ext, bool)       # look 3 frames beyond the event: speech starting right after it
        for k in range(-ext, nfr + ext):
            s0 = a0 + k * h
            if s0 < 0 or s0 + h > len(M):
                continue
            m = mk[s0 - lo:s0 + h - lo] if lo <= s0 and s0 + h <= hi else M[s0:s0 + h]
            o = x[s0:s0 + h]; wide = 10 * np.log10((((o[:, 0] - o[:, 1]) / 2) ** 2).mean() + 1e-12) - 10 * np.log10((M[s0:s0 + h] ** 2).mean() + 1e-12)
            vf[k + ext] = voiced(m, sr) > 0.65 and wide < -12 and 10 * np.log10((m ** 2).mean() + 1e-12) > -55   # speech is periodic AND mono
        sp = vf.copy()                                                # keep a voiced frame's neighbours (120 ms): unvoiced word edges belong to the word
        for d in (1, 2, 3):
            sp[d:] |= vf[:-d]; sp[:-d] |= vf[d:]
        sp = sp[ext:ext + nfr]
        fr = ["mix" if v else "cut" for v in sp]
        if not fr:
            continue
        runs = []; i = 0
        while i < len(fr):
            j = i
            while j < len(fr) and fr[j] == fr[i]: j += 1
            runs.append((fr[i], a0 + i * h, a0 + j * h)); i = j
        kinds = {k for k, _, _ in runs}
        log.append(dict(start=round(a0 / sr, 2), end=round(b0 / sr, 2), kind="mixed" if "mix" in kinds else "effect_only", runs=[(k, round(s / sr, 2), round(e / sr, 2)) for k, s, e in runs]))
        for kind, s, e in runs:
            if s > pos:
                segs.append(("keep", M[pos:s]))
            if kind == "cut":
                lead = (s / sr < 0.8 and keep_start is False and not segs)
                segs.append(("cut", np.zeros(0) if lead else np.zeros(min(int(max_cut * sr), e - s))))
            else:
                segs.append(("mix", mk[s - lo:e - lo]))
            pos = e
    segs.append(("keep", M[pos:]))
    out = []
    for i, (k, a) in enumerate(segs):
        a = a.copy()
        if len(a) > 2 * fade and k != "cut":
            if i > 0: a[:fade] *= np.linspace(0, 1, fade)
            if i < len(segs) - 1: a[-fade:] *= np.linspace(1, 0, fade)
        out.append(a)
    return np.concatenate(out), log


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("src"); ap.add_argument("out"); ap.add_argument("--thr", type=float, default=-30.0)
    ap.add_argument("--review", default=""); ap.add_argument("--keep-start", action="store_true")
    a = ap.parse_args(); x, sr = load_stereo(a.src); y, log = run(x, sr, a.thr, a.keep_start)
    tmp = a.out + ".44k.wav"; wavfile.write(tmp, sr, (np.clip(y, -1, 1) * 32767).astype(np.int16))
    subprocess.run(["ffmpeg", "-nostdin", "-loglevel", "error", "-y", "-i", tmp, "-ac", "1", "-ar", "16000", a.out], check=True); os.remove(tmp)
    json.dump(log, open(a.out + ".decisions.json", "w"), indent=1)
    mixed = [e for e in log if e["kind"] == "mixed"]
    print(f"{len(log)} effect events: {len(log) - len(mixed)} effect only (cut), {len(mixed)} mixed with speech (masked); output {len(y) / sr:.1f} s of {len(x) / sr:.1f} s")
    if a.review:
        os.makedirs(a.review, exist_ok=True); M0 = (x[:, 0] + x[:, 1]) / 2
        for i, e in enumerate(mixed[:30]):
            s0, e0 = max(0, e["start"] - 1.5), e["end"] + 1.5
            for nm, sig in (("before", M0[int(s0 * sr):int(e0 * sr)]),):
                wavfile.write(os.path.join(a.review, f"{i + 1:02d}_{e['start']:.1f}s_before.wav"), sr, (np.clip(sig, -1, 1) * 32767).astype(np.int16))
