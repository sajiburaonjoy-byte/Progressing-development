"""Video / audio -> 16 kHz mono FLAC chunks for training (lossless, ffmpeg only).

  python -m voicelab.ingest SRC DST [--seg 600]

SRC: folder of videos or audio.  A sub-folder name = speaker name; files directly in SRC belong to speaker "main".
Output: DST/<speaker>/<name>_<hash>_000.flac ...  (10-minute pieces keep every file far below GitHub's 100 MB limit).
Nothing is denoised or loudness-changed here: training audio keeps its own constant gain (see master.py).
Already converted files are skipped (DST/.done).
"""
import argparse
import hashlib
import os
import re
import subprocess
from .stage1 import MEDIA


def ingest(src, dst, seg=600):
    from .handler.cli import extract
    n = extract(src, dst, seg=seg)
    print(f"{n} new file(s) converted")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("src"); ap.add_argument("dst"); ap.add_argument("--seg", type=int, default=600)
    a = ap.parse_args()
    ingest(a.src, a.dst, a.seg)
