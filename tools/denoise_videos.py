"""Denoise extracted video audio (mid channel) piece by piece and write FLAC + a JSON report.
  python tools/denoise_videos.py RAWDIR OUTDIR PREFIX --strength 0.5 [--auto]
Peak-safe (no clipping), no loudness change beyond what denoise() does; originals stay in RAWDIR."""
import argparse, glob, json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from voicelab import audio, preprocess
from voicelab.preprocess import load_any
from voicelab.handler.cli import save_flac

ap = argparse.ArgumentParser(); ap.add_argument("raw"); ap.add_argument("out"); ap.add_argument("prefix")
ap.add_argument("--strength", type=float, default=0.5); ap.add_argument("--auto", action="store_true")
a = ap.parse_args()
rep = []
for i, f in enumerate(sorted(g for g in glob.glob(a.raw + "/*.flac") if not g.endswith(".side.flac"))):
    y = load_any(f)
    lo0, hi0 = preprocess.level_stats(y)
    z, used = preprocess.denoise_long(y, a.strength, auto=a.auto)
    z = z * min(1.0, 0.98 / max(np.abs(z).max(), 1e-9))
    lo1, hi1 = preprocess.level_stats(z)
    rms = lambda x: float(20 * np.log10(np.sqrt(np.mean(x[np.abs(x) > 0.1 * np.abs(x).max()] ** 2)) + 1e-9))
    name = f"{a.prefix}_{i:03d}.flac"
    save_flac(os.path.join(a.out, name), z)
    rep.append(dict(file=name, seconds=round(len(y) / 16000, 2), strength=used,
                    noise_db=[round(lo0, 1), round(lo1, 1)], speech_db=[round(hi0, 1), round(hi1, 1)],
                    snr_db=[round(hi0 - lo0, 1), round(hi1 - lo1, 1)], speech_rms_change_db=round(rms(z) - rms(y), 2),
                    peak=round(float(np.abs(z).max()), 3)))
    print(rep[-1], flush=True)
json.dump(rep, open(os.path.join(a.out, a.prefix + "_denoise_report.json"), "w"), indent=1)
