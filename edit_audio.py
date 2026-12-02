"""Remove sound effects from a recording whose speaker is mono (identical left/right).

  python tools/edit_audio.py VIDEO_OR_AUDIO OUT.wav [--cut A-B ...] [--start S] [--end E]

Effects that are not mono (side/mid > -30 dB) are detected automatically and reported. --cut/--start/--end are the decisions that
were checked by eye/ear: a cut piece is replaced by 0.2 s of silence; where speech and effect overlap (--mask A-B) the
non-mono part is attenuated bin by bin (speech is mono, so bins with a lot of side energy are effect).
"""
import argparse, os, subprocess, tempfile
import numpy as np
from scipy.io import wavfile
from scipy.signal import stft, istft


def load_stereo(src, sr=44100):
    t = os.path.join(tempfile.mkdtemp(), "s.wav")
    subprocess.run(["ffmpeg", "-nostdin", "-loglevel", "error", "-y", "-i", src, "-vn", "-map", "0:a:0", "-ac", "2", "-ar", str(sr), t], check=True)
    _, x = wavfile.read(t)
    return x.astype(np.float32) / 32768, sr


def wide_regions(x, sr, thr=-30.0, step=0.05):
    M, S = (x[:, 0] + x[:, 1]) / 2, (x[:, 0] - x[:, 1]) / 2
    h = int(step * sr); n = len(M) // h
    e = lambda a: 10 * np.log10((a[:n * h].reshape(n, h) ** 2).mean(1) + 1e-12)
    em, es = e(M), e(S); idx = np.where((em > -50) & (es - em > thr))[0]; out = []; s = p = None
    for i in idx:
        if s is None: s = p = i
        elif i - p <= 4: p = i
        else: out.append((s * step, (p + 1) * step)); s = p = i
    if s is not None: out.append((s * step, (p + 1) * step))
    return out


def stereo_mask(x, sr, a, b):
    seg = x[int(a * sr):int(b * sr)]
    f, t, L = stft(seg[:, 0], sr, nperseg=1024); _, _, R = stft(seg[:, 1], sr, nperseg=1024)
    M, S = (L + R) / 2, (L - R) / 2
    g = np.clip(1 - (np.abs(S) / (np.abs(M) + 1e-9)) ** 2, 0, 1) ** 2
    m = istft(M * g, sr, nperseg=1024)[1][:len(seg)]
    return np.pad(m, (0, len(seg) - len(m)))


def edit(x, sr, start, end, cuts, masks):
    M = (x[:, 0] + x[:, 1]) / 2
    for a, b in masks:
        i, j = int(a * sr), int(b * sr); w = np.linspace(0, 1, int(0.03 * sr))
        new = stereo_mask(x, sr, a, b); new[:len(w)] = M[i:i + len(w)] * (1 - w) + new[:len(w)] * w
        M[i:j] = new
    parts, pos = [], int(start * sr)
    fade = int(0.01 * sr); sil = np.zeros(int(0.2 * sr), np.float32)
    for a, b in sorted(cuts):
        seg = M[pos:int(a * sr)].copy(); seg[-fade:] *= np.linspace(1, 0, fade); parts += [seg, sil]; pos = int(b * sr)
    seg = M[pos:int(end * sr)].copy() if end else M[pos:]
    seg[:fade] *= np.linspace(0, 1, fade); parts.append(seg)
    return np.concatenate(parts)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("src"); ap.add_argument("out")
    ap.add_argument("--start", type=float, default=0); ap.add_argument("--end", type=float, default=0)
    ap.add_argument("--cut", action="append", default=[]); ap.add_argument("--mask", action="append", default=[])
    a = ap.parse_args(); x, sr = load_stereo(a.src)
    print("non-mono (effect) regions found:", [(round(p, 2), round(q, 2)) for p, q in wide_regions(x, sr)])
    pr = lambda l: [tuple(float(v) for v in s.split("-")) for s in l]
    y = edit(x, sr, a.start, a.end, pr(a.cut), pr(a.mask))
    tmp = a.out + ".44k.wav"; wavfile.write(tmp, sr, (np.clip(y, -1, 1) * 32767).astype(np.int16))
    subprocess.run(["ffmpeg", "-nostdin", "-loglevel", "error", "-y", "-i", tmp, "-ac", "1", "-ar", "16000", a.out], check=True); os.remove(tmp)
