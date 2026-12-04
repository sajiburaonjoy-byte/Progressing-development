"""Resumable, incremental CPU trainer.

  python -m voicelab.train --data DATA --ckpt CKPT --steps 500     # run 500 MORE steps
Run it as many times as you like; every run continues exactly where the last stopped.
Ctrl-C / SIGTERM stops cleanly after the current step and saves.
"""
import argparse
import json
import os
import signal
import time
import numpy as np
from . import nn
from .data import Batcher, Corpus
from .model import VoiceModel


def lr_at(step, base, warmup):
    return base * min(1.0, (step + 1) / warmup)


def save_ckpt(path, model, opt, batcher, step, extra):
    tmp = path + ".tmp.npz"
    arrs = {"p/" + k: v.data for k, v in model.p.items()}
    arrs.update({"m/" + k: v for k, v in opt.m.items()})
    arrs.update({"v/" + k: v for k, v in opt.v.items()})
    meta = dict(step=step, adam_t=opt.t, batcher=batcher.state(), cfg=model.cfg, **extra)
    arrs["meta"] = np.frombuffer(json.dumps(meta).encode(), dtype=np.uint8)
    np.savez(tmp, **arrs)
    os.replace(tmp, path)                          # atomic: never a half-written checkpoint


def load_ckpt(path, model, opt, batcher):
    z = np.load(path)
    meta = json.loads(bytes(z["meta"]).decode())
    old_cfg = meta.get("cfg", {})
    if int(old_cfg.get("n_spk", 0)) != 0:
        raise ValueError("checkpoint contains speaker-identity conditioning; use a fresh checkpoint directory for style-only training")
    if bool(old_cfg.get("style", False)) != bool(model.cfg.get("style", False)):
        raise ValueError("checkpoint style configuration differs; use a fresh checkpoint directory")
    for k in model.p:
        if "p/" + k not in z.files:            # parameter added in a later version: keep its init
            continue
        model.p[k].data = z["p/" + k].astype(nn.DT)
        opt.m[k], opt.v[k] = z["m/" + k], z["v/" + k]
    opt.t = meta["adam_t"]
    batcher.load(meta["batcher"])
    return meta


def run(data, ckpt_dir, steps, bs=8, lr=2e-3, warmup=100, save_every=100, seed=0, quiet=False, cfg=None):
    os.makedirs(ckpt_dir, exist_ok=True)
    corpus = Corpus(data)
    cfg = dict(cfg or {})
    cfg.setdefault("style", True)   # multi-speaker training learns style only, never a speaker-id embedding
    cfg["n_spk"] = 0
    model = VoiceModel(cfg, seed=seed)
    opt = nn.Adam(model.p)
    batcher = Batcher(len(corpus), bs, seed)
    latest = os.path.join(ckpt_dir, "latest.npz")
    step = 0
    if os.path.exists(latest):
        meta = load_ckpt(latest, model, opt, batcher)
        step = meta["step"]
        if not quiet:
            print(f"resumed at step {step} (epoch {batcher.epoch})")
    stop = {"flag": False}
    for s in (signal.SIGINT, signal.SIGTERM):
        signal.signal(s, lambda *_: stop.__setitem__("flag", True))
    log = open(os.path.join(ckpt_dir, "train_log.tsv"), "a")
    if step == 0:
        log.write("step\tepoch\tloss\tmel_l1\tdur_mse\tproto_l1\tgrad_norm\tsec\n")
    extra = dict(mel_mean=corpus.mean.tolist(), mel_std=corpus.std.tolist(),
                 training_speakers=len(corpus.spk_names), conditioning="speaker-neutral-style-only")
    end = step + steps
    t0 = time.time()
    while step < end and not stop["flag"]:
        ids = batcher.next()
        tok, tm, du, mel = corpus.batch(ids)
        loss, lm, ld, lp = model.loss(tok, tm, du, mel)
        loss.backward()
        gn = opt.step(lr_at(step, lr, warmup))
        step += 1
        log.write(f"{step}\t{batcher.epoch}\t{float(loss.data):.5f}\t{lm:.5f}\t{ld:.5f}\t{lp:.5f}\t{gn:.3f}\t{time.time()-t0:.1f}\n")
        if step % save_every == 0:
            log.flush(); save_ckpt(latest, model, opt, batcher, step, extra)
            if not quiet:
                print(f"step {step}  mel_l1 {lm:.4f}  dur_mse {ld:.4f}  ({time.time()-t0:.0f}s)", flush=True)
    log.close()
    save_ckpt(latest, model, opt, batcher, step, extra)
    return model, step


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True); ap.add_argument("--ckpt", required=True)
    ap.add_argument("--steps", type=int, default=500); ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2e-3); ap.add_argument("--save-every", type=int, default=100)
    a = ap.parse_args()
    run(a.data, a.ckpt, a.steps, a.bs, a.lr, save_every=a.save_every)
