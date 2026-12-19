"""Future-proof atomic checkpoint manager for voicelab_pt (Stage 1 & Stage 2 reusable)."""
import os
import pathlib
import torch

SCHEMA_VERSION = 2  # v2: SpeechT5 Slaney log10 amplitude mel space


def atomic_save(payload: dict, path: pathlib.Path):
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, str(tmp))
    os.replace(str(tmp), str(path))


def save_bundle(path: pathlib.Path, *, model, optimizer, step: int, cfg: dict, meta: dict | None = None):
    payload = {
        "schema_version": SCHEMA_VERSION,
        "step": int(step),
        "cfg": dict(cfg),
        "meta": dict(meta or {}),
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict() if optimizer is not None else None,
    }
    atomic_save(payload, path)


def load_bundle(path: pathlib.Path, *, model, optimizer=None, expected_cfg: dict | None = None, log=print):
    path = pathlib.Path(path)
    if not path.exists():
        return 0, {}
    try:
        payload = torch.load(str(path), map_location="cpu", weights_only=False)
    except Exception as exc:
        log(f"[ckpt] Could not load {path.name} ({exc}); starting fresh.")
        return 0, {}
    if payload.get("schema_version") != SCHEMA_VERSION:
        log(f"[ckpt] Schema mismatch in {path.name}; starting fresh.")
        return 0, {}
    if expected_cfg is not None and payload.get("cfg") != expected_cfg:
        old_cfg = payload.get("cfg")
        log(f"[ckpt] Config changed for {path.name} ({old_cfg} != {expected_cfg}); starting fresh.")
        return 0, {}
    try:
        model.load_state_dict(payload["model"], strict=True)
        if optimizer is not None and payload.get("optimizer") is not None:
            optimizer.load_state_dict(payload["optimizer"])
    except Exception as exc:
        log(f"[ckpt] Weight load mismatch in {path.name} ({exc}); starting fresh.")
        return 0, {}
    step = int(payload.get("step", 0))
    meta = dict(payload.get("meta", {}))
    log(f"[ckpt] Resumed {path.name} from step={step}")
    return step, meta
