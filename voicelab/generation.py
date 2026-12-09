"""Pipeline generation: a training run only continues from checkpoints written by the SAME generation.

Anything older (other file names, other generation marker, no marker) is deleted before training starts, so a new
pipeline never inherits a model or cached features produced by older code. Bump GENERATION when the pipeline changes
in a way that makes old checkpoints or caches meaningless."""
import os
import shutil

GENERATION = "g6-fleursfix"
MARKER = "GENERATION"
KEEP = ("fleurs",)


def ensure_fresh(work, force=False, log=print):
    """Wipe work/ unless it was written by this generation (and force is False). Returns True if training starts from scratch.
    work/fleurs (the shard cursor of the current chain, fetched before this call) is never wiped."""
    marker = os.path.join(work, MARKER)
    current = open(marker).read().strip() if os.path.exists(marker) else None
    has_content = os.path.isdir(work) and any(n != MARKER and n not in KEEP for n in os.listdir(work))
    if force or (has_content and current != GENERATION):
        reason = "--fresh requested" if force else f"found generation {current!r}, this pipeline is {GENERATION!r}"
        if has_content:
            log(f"[fresh start] {reason}: deleting old checkpoints, caches and split state in {work}")
            for name in os.listdir(work):
                if name in KEEP:
                    continue
                p = os.path.join(work, name)
                shutil.rmtree(p) if os.path.isdir(p) else os.remove(p)
        os.makedirs(work, exist_ok=True)
        open(marker, "w").write(GENERATION + "\n")
        return True
    os.makedirs(work, exist_ok=True)
    fresh = not has_content
    open(marker, "w").write(GENERATION + "\n")
    return fresh
