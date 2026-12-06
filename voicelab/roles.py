"""Single source of truth for who is who: data/roles.json.

train      speakers the model learns sound, tone and style from
unseen     speaker the model never trains on; only its tone/style is tested
reference  voices whose real recorded sounds are used as the OUTPUT voice (normally training speakers)
excluded   folders that are not speakers for this experiment at all (speech mixed with music/effects); never read"""
import json
import os

KEYS = ("train", "unseen", "reference", "excluded")


def load(path):
    r = json.load(open(path))
    for k in KEYS:
        r.setdefault(k, [])
    clash = (set(r["train"]) | set(r["unseen"]) | set(r["reference"])) & set(r["excluded"])
    if clash:
        raise SystemExit(f"{path}: {sorted(clash)} are both used and excluded")
    if set(r["train"]) & set(r["unseen"]):
        raise SystemExit(f"{path}: train and unseen overlap: {sorted(set(r['train']) & set(r['unseen']))}")
    if not r["train"] or not r["unseen"]:
        raise SystemExit(f"{path}: needs at least one train and one unseen speaker")
    bad = [s for s in r["reference"] if s not in r["train"]]
    if bad:
        raise SystemExit(f"{path}: reference voices must be training speakers: {bad}")
    return r


def check_audio(roles, audio_root):
    missing = [s for s in roles["train"] + roles["unseen"] if not any(
        f.lower().endswith((".flac", ".wav", ".mp3", ".m4a", ".ogg", ".opus", ".mp4", ".mkv", ".webm"))
        for f in (os.listdir(os.path.join(audio_root, s)) if os.path.isdir(os.path.join(audio_root, s)) else []))]
    if missing:
        raise SystemExit(f"roles.json names speakers without audio in {audio_root}: {missing}")
