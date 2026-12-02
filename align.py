"""Model-based alignment (iterative Viterbi / hard-EM).

Each round:  train the model on the current durations  ->  its prototype head predicts a mean mel
per token  ->  monotonic dynamic programming finds the frame->token assignment (every token >= 1
frame, order preserved) that best matches the real mel  ->  new durations replace the old ones.
Flat start: round 0 uses the crude proportional split from data.rough_align.

    python -m voicelab.align --data DATA --ckpt CKPT --rounds 8 --steps 600
"""
import argparse
import json
import os
import numpy as np
from . import nn, train
from .data import Corpus


def viterbi_durations(cost):
    """cost (T tokens, F frames) -> (durations per token, mean cost per frame) or None if F < T."""
    T, F = cost.shape
    if F < T:
        return None
    INF = 1e18
    Q = np.full((T, F), INF)
    back = np.zeros((T, F), bool)               # True: frame came from the previous token
    Q[0, 0] = cost[0, 0]
    for f in range(1, F):
        stay = Q[:, f - 1]
        adv = np.concatenate([[INF], Q[:-1, f - 1]])
        take = adv < stay
        Q[:, f] = np.where(take, adv, stay) + cost[:, f]
        back[:, f] = take
    path = np.zeros(F, np.int64)
    t = T - 1
    for f in range(F - 1, -1, -1):
        path[f] = t
        if back[t, f]:
            t -= 1
    return np.bincount(path, minlength=T), float(Q[T - 1, F - 1] / F)


def realign_all(model, corpus, data_dir):
    out, costs, changed, ones = {}, [], [], 0
    total_tok = 0
    for uid, (tok, du, mel) in zip(corpus.ids, corpus.items):
        with nn.no_grad():
            h = model.encode(tok[None], np.ones((1, len(tok))))
            proto = model.predict_proto(h).data[0]                   # (T, n_mels)
        cost = np.abs(mel[None, :, :] - proto[:, None, :]).mean(-1)  # (T, F)
        r = viterbi_durations(cost)
        if r is None:
            out[uid] = du.tolist()
            continue
        d, c = r
        costs.append(c)
        changed.append(np.abs(np.cumsum(d)[:-1] - np.cumsum(du)[:-1]).mean())
        ones += int((d == 1).sum()); total_tok += len(d)
        out[uid] = d.tolist()
    tmp = os.path.join(data_dir, "align.json.tmp")
    json.dump(out, open(tmp, "w"))
    os.replace(tmp, os.path.join(data_dir, "align.json"))
    return dict(cost=float(np.mean(costs)), moved=float(np.mean(changed)), one_frame=ones / max(1, total_tok))


def boundary_error(corpus, truth):
    """Mean |boundary - true boundary| in frames, and share within +-1 frame (synthetic data only)."""
    errs = []
    for uid, (_, du, _) in zip(corpus.ids, corpus.items):
        a, b = np.cumsum(du)[:-1], np.cumsum(truth[uid])[:-1]
        if len(a) == len(b):
            errs.append(np.abs(a - b))
    e = np.concatenate(errs)
    return float(e.mean()), float((e <= 1).mean())


def run_rounds(data_dir, ckpt_dir, rounds, steps, log=print, **kw):
    tp = os.path.join(data_dir, "truth_durs.json")
    truth = json.load(open(tp)) if os.path.exists(tp) else None

    def report(tag, st=None):
        msg = tag
        if truth:
            me, w1 = boundary_error(Corpus(data_dir), truth)
            msg += f"  boundary error {me:.2f} frames, within +-1: {100*w1:.0f}%"
        if st:
            msg += f"  | DP cost {st['cost']:.4f}, 1-frame tokens {100*st['one_frame']:.1f}%, boundaries moved {st['moved']:.2f}"
        log(msg)

    report("round 0 (flat start)")
    hist = []
    for r in range(1, rounds + 1):
        model, step = train.run(data_dir, ckpt_dir, steps, quiet=True, **kw)
        st = realign_all(model, Corpus(data_dir), data_dir)
        report(f"round {r} (step {step})", st)
        hist.append(st)
    return hist


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True); ap.add_argument("--ckpt", required=True)
    ap.add_argument("--rounds", type=int, default=8); ap.add_argument("--steps", type=int, default=600)
    a = ap.parse_args()
    run_rounds(a.data, a.ckpt, a.rounds, a.steps)
