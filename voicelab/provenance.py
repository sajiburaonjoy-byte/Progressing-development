"""Provenance for synthetic audio: every generated file is listed with its hash, its pipeline generation and its reference voice.

Voice cloning can be misused. This module records that a file is AI-generated and from which reference recording, so it can
be disclosed or checked later. It is bookkeeping, not an inaudible watermark (a robust watermark is a separate, later module)."""
import hashlib
import json
import os
import time

from . import generation

NOTICE = ("AI-generated or AI-modified audio. Use a real person's voice as reference only with that person's consent; "
          "disclose that the audio is synthetic.")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_manifest(folder, references=None, extra=None, name="PROVENANCE.json"):
    files = sorted(f for f in os.listdir(folder) if f.lower().endswith((".wav", ".flac")))
    info = {"notice": NOTICE, "pipeline_generation": generation.GENERATION, "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "git_commit": os.environ.get("GITHUB_SHA", "unknown"),
            "reference_recordings": {k: sha256(v) for k, v in (references or {}).items() if os.path.exists(v)},
            "files": {f: sha256(os.path.join(folder, f)) for f in files}}
    info.update(extra or {})
    json.dump(info, open(os.path.join(folder, name), "w"), indent=2, ensure_ascii=False)
    return info


def stamp(wav_path, reference=None, extra=None):
    """Sidecar <file>.provenance.json next to a single generated file."""
    info = {"notice": NOTICE, "pipeline_generation": generation.GENERATION, "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "sha256": sha256(wav_path), "reference_recording_sha256": sha256(reference) if reference and os.path.exists(reference) else None}
    info.update(extra or {})
    json.dump(info, open(wav_path + ".provenance.json", "w"), indent=2, ensure_ascii=False)
    return info
