"""Add a NEW voice to an already trained multi-voice model with very little data.

Only one new row of the speaker table is trained (a few dozen numbers); everything else is frozen, so the
tone / style / manner learned from the other voices is kept and CPU time is minutes.  The long-term mean mel
and speaking rate of the new voice are measured from its own clips, which is what lets a style learned from
other people be applied to it.
"""
import numpy as np
from . import nn
from .data import Batcher


def adapt_speaker(model, corpus, steps=300, lr=0.05, bs=4, seed=0, log=None):
    new = model.add_speaker()
    mean, rate = corpus.speaker_stats(1)
    model.spk_mean[new], model.spk_rate[new] = mean[0], rate[0]
    emb = model.p["spk.emb"]
    opt = nn.Adam({"spk.emb": emb})
    batcher = Batcher(len(corpus), min(bs, len(corpus)), seed)
    keep = np.zeros_like(emb.data); keep[new] = 1.0
    for step in range(steps):
        ids = batcher.next()
        tok, tm, du, mel = corpus.batch(ids)
        loss, lm, _, _ = model.loss(tok, tm, du, mel, spk=np.full(len(ids), new))
        loss.backward()
        for k, p in model.p.items():
            if k != "spk.emb":
                p.grad = None                      # frozen
        emb.grad = emb.grad * keep                 # only the new row moves
        opt.step(lr)
        if log and (step + 1) % 100 == 0:
            log(f"  adapt step {step+1}: mel L1 {lm:.4f}")
    return new
