import argparse
import json
import os
import time

import numpy as np
import torch

from .dataset import collate, eval_windows, list_speakers, load_speakers, make_scaler, sample_batch
from .model import Interpreter, loss_fn

PHYS = {"pitch": "semitones", "energy": "dB", "length": "log-seconds", "slope": "semitones"}


def to_tensors(b):
    return {k: torch.as_tensor(v) for k, v in b.items()}


def _corr(a, b):
    if len(a) < 3 or np.std(a) < 1e-9 or np.std(b) < 1e-9:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def _f1(score, truth):
    r = float(truth.mean())
    if r <= 0 or r >= 1:
        return 0.0, r
    thr = np.quantile(score, 1 - r)
    pred = score >= thr
    tp = float((pred & (truth > 0)).sum())
    p = tp / max(pred.sum(), 1)
    q = tp / max(truth.sum(), 1)
    return (2 * p * q / (p + q) if p + q > 0 else 0.0), r


@torch.no_grad()
def run_items(model, items, scaler, condition):
    sel = []
    for c, own, other, k in items:
        st = own if condition == "own" else other
        if st is not None:
            sel.append((c, st, k))
    acc = {k: ([], []) for k in ["pitch", "energy", "length", "slope"]}
    pa, pt, la, lt = [], [], [], []
    for i in range(0, len(sel), 32):
        b = collate(sel[i:i + 32], scaler)
        t = to_tensors(b)
        o = model(t["content"], t["mask"], t["style"], t["smask"])
        m = b["mask"]
        vm = m & (b["voiced"] > 0)
        for k in acc:
            mk = m if k in ("energy", "length") else vm
            acc[k][0].append(o[k].numpy()[mk])
            acc[k][1].append(b[k][mk])
        pm = m.copy()
        pm[np.arange(len(m)), m.sum(1) - 1] = False
        pa.append(torch.sigmoid(o["pause_logit"]).numpy()[pm])
        pt.append(b["has_pause"][pm])
        hp = pm & (b["has_pause"] > 0)
        la.append(o["pause_len"].numpy()[hp])
        lt.append(b["pause_len"][hp])
    if not sel:
        return None
    res = {"windows": len(sel)}
    for k, (p, t) in acc.items():
        p, t = np.concatenate(p), np.concatenate(t)
        sd = scaler[k][1]
        res[k] = {"corr": round(_corr(p, t), 3), "mae": round(float(np.abs(p - t).mean() * sd), 3),
                  "baseline_mae": round(float(np.abs(t).mean() * sd), 3), "unit": PHYS[k]}
    pa, pt = np.concatenate(pa), np.concatenate(pt)
    f1, rate = _f1(pa, pt)
    res["pause"] = {"f1": round(f1, 3), "chance_f1": round(rate, 3),
                    "length_corr": round(_corr(np.concatenate(la), np.concatenate(lt)), 3)}
    return res


@torch.no_grad()
def style_vectors(model, items, scaler):
    out, lab = [], []
    for i in range(0, len(items), 64):
        chunk = [(c, s, k) for c, s, _, k in items[i:i + 64]]
        b = collate(chunk, scaler)
        t = to_tensors(b)
        out.append(model.encode_style(t["style"], t["smask"]).numpy())
        lab.append(b["spk"])
    return np.concatenate(out), np.concatenate(lab)


def speaker_probe(model, speakers, scaler):
    tr = eval_windows(speakers, scaler, "train", seed=5, max_windows=900)
    va = eval_windows(speakers, scaler, "val", seed=6, max_windows=400)
    if len(speakers) < 2 or not tr or not va:
        return None
    Xt, yt = style_vectors(model, tr, scaler)
    Xv, yv = style_vectors(model, va, scaler)
    mu, sd = Xt.mean(0), Xt.std(0) + 1e-6
    Xt, Xv = (Xt - mu) / sd, (Xv - mu) / sd
    Y = np.eye(len(speakers))[yt]
    W = np.linalg.solve(Xt.T @ Xt + 10.0 * np.eye(Xt.shape[1]), Xt.T @ Y)
    acc = float(((Xv @ W).argmax(1) == yv).mean())
    major = float(np.bincount(yv, minlength=len(speakers)).max() / len(yv))
    return {"accuracy": round(acc, 3), "majority_rate": round(major, 3), "speakers": len(speakers)}


def full_eval(model, train_sp, unseen_sp, scaler):
    model.eval()
    rep = {}
    seen = eval_windows(train_sp, scaler, "val", style_pool=train_sp, seed=1)
    rep["seen_speakers_heldout"] = {c: run_items(model, seen, scaler, c) for c in ("own", "other")}
    if unseen_sp:
        un = eval_windows(unseen_sp, scaler, "train", style_pool=train_sp, seed=2)
        un += eval_windows(unseen_sp, scaler, "val", style_pool=train_sp, seed=3)
        rep["unseen_speakers"] = {c: run_items(model, un, scaler, c) for c in ("own", "other")}
    rep["style_speaker_leak"] = speaker_probe(model, train_sp, scaler)
    model.train()
    return rep


def diagnosis(rep, meta):
    L = [f"Interpreter run: {meta['steps']} steps, {meta['minutes']:.1f} min, {meta['train_speakers']} training speakers, "
         f"{meta['unseen_speakers']} unseen speakers, {meta['train_units']} training units."]
    for part, label in [("seen_speakers_heldout", "Held-out parts of training speakers"), ("unseen_speakers", "Speakers never trained on")]:
        if part not in rep:
            continue
        for cond, name in [("own", "style taken from the same speaker"), ("other", "style taken from a different speaker")]:
            r = rep[part].get(cond)
            if not r:
                continue
            L.append(f"{label}, {name} ({r['windows']} windows):")
            for k in ["pitch", "energy", "length", "slope"]:
                x = r[k]
                L.append(f"  {k}: correlation {x['corr']}, error {x['mae']} {x['unit']} (constant guess {x['baseline_mae']})")
            p = r["pause"]
            L.append(f"  pauses: F1 {p['f1']} (chance {p['chance_f1']}), pause-length correlation {p['length_corr']}")
    leak = rep.get("style_speaker_leak")
    if leak:
        L.append(f"Speaker leakage in the style vector: a linear probe identifies the speaker with accuracy {leak['accuracy']} "
                 f"(majority guess {leak['majority_rate']}, {leak['speakers']} speakers).")
    return "\n".join(L)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--audio", default="data/audio")
    ap.add_argument("--stream", default="data/_stream")
    ap.add_argument("--roles", default="data/roles.json")
    ap.add_argument("--work", default="work_interp")
    ap.add_argument("--out", default="out_interp")
    ap.add_argument("--minutes", type=float, default=30.0)
    ap.add_argument("--steps", type=int, default=200000)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--adv", type=float, default=0.3)
    ap.add_argument("--max-sec", type=float, default=None)
    ap.add_argument("--eval-every", type=int, default=3000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--fresh", action="store_true")
    a = ap.parse_args(argv)

    t0 = time.time()
    os.makedirs(a.out, exist_ok=True)
    os.makedirs(os.path.join(a.work, "ckpt"), exist_ok=True)
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)

    train_files, unseen_files = list_speakers(a.audio, a.stream, a.roles)
    cache = os.path.join(a.work, "cache")
    print("training speakers:")
    train_sp = load_speakers(train_files, cache, a.max_sec)
    print("unseen speakers:")
    unseen_sp = load_speakers(unseen_files, cache, a.max_sec)
    train_sp = [s for s in train_sp if s.units("train") >= 16]
    if not train_sp:
        raise SystemExit("no usable training speakers")
    for i, s in enumerate(train_sp):
        s.index = i

    ck_path = os.path.join(a.work, "ckpt", "interp.pt")
    names = [s.name for s in train_sp]
    n_spk = len(train_sp) if len(train_sp) >= 2 else 0
    scaler = make_scaler(train_sp)
    model = Interpreter(n_spk=n_spk)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-2)
    step = 0
    if os.path.isfile(ck_path) and not a.fresh:
        ck = torch.load(ck_path, map_location="cpu", weights_only=False)
        if ck["names"] == names:
            model.load_state_dict(ck["model"])
            opt.load_state_dict(ck["opt"])
            step, scaler = ck["step"], ck["scaler"]
            print(f"resumed at step {step}")
        else:
            print("checkpoint belongs to a different speaker set, starting fresh")

    def save(path):
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "step": step, "scaler": scaler,
                    "names": names, "cfg": model.cfg}, path)

    total_units = sum(s.units("train") for s in train_sp)
    print(f"{len(train_sp)} training speakers, {total_units} training units; training for up to {a.minutes} min")
    model.train()
    deadline = t0 + a.minutes * 60
    ramp = 2000
    run = {}
    while step < a.steps and time.time() < deadline:
        b = sample_batch(train_sp, scaler, rng, a.batch, "train")
        lam = a.adv * min(1.0, step / ramp) if n_spk else 0.0
        out = model(*(torch.as_tensor(b[k]) for k in ("content", "mask", "style", "smask")), adv_lambda=lam)
        loss, parts = loss_fn(out, b, lam)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        step += 1
        for k, v in parts.items():
            run[k] = run.get(k, 0.0) * 0.98 + float(v) * 0.02
        if step % 500 == 0:
            print(f"step {step} loss " + " ".join(f"{k} {v:.3f}" for k, v in run.items()), flush=True)
        if step % 1000 == 0:
            save(ck_path)
        if a.eval_every and step % a.eval_every == 0:
            print(diagnosis(full_eval(model, train_sp, unseen_sp, scaler),
                            dict(steps=step, minutes=(time.time() - t0) / 60, train_speakers=len(train_sp),
                                 unseen_speakers=len(unseen_sp), train_units=total_units)), flush=True)

    save(ck_path)
    rep = full_eval(model, train_sp, unseen_sp, scaler)
    meta = dict(steps=step, minutes=(time.time() - t0) / 60, train_speakers=len(train_sp),
                unseen_speakers=len(unseen_sp), train_units=total_units)
    json.dump({"meta": meta, "report": rep}, open(os.path.join(a.out, "interp_report.json"), "w"), indent=2)
    text = diagnosis(rep, meta)
    open(os.path.join(a.out, "INTERP_DIAGNOSIS.txt"), "w", encoding="utf-8").write(text + "\n")
    torch.save({"model": model.state_dict(), "scaler": scaler, "cfg": model.cfg, "names": names},
               os.path.join(a.out, "interpreter.pt"))
    print(text)


if __name__ == "__main__":
    main()
