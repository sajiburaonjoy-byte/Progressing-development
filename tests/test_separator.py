"""trainable speech separator: shapes, exact speech+rest identity, a short training run that learns, checkpoint resume (procedural sources, no data needed)."""
import os, sys, tempfile, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from voicelab import audio, nn
from voicelab.handler import separator as sep, synth

with tempfile.TemporaryDirectory() as d:
    data = os.path.join(d, "handler"); work = os.path.join(d, "work")
    mix, lab, speech, foreign, det = synth.sample(3, 0, data, True)
    X = sep.features(mix, det.get("side")); assert X.shape[1] == sep.DIM and len(X) == len(mix) // audio.HOP + 1
    mk = sep.mask_to_bins(np.full((len(X), sep.NB), .5, np.float32)); assert mk.shape == (len(X), audio.N_FFT // 2 + 1) and np.allclose(mk, .5)
    m = sep.MaskSeparator(0); sp, rest = m.separate(mix, det.get("side")); assert len(sp) == len(mix) and np.allclose(sp + rest, mix)   # untrained: passes (almost) everything
    ref = synth.procedural("speech", 4 * audio.SR, np.random.default_rng(1)); assert sep.si_sdr(ref, ref) == 50.0 and sep.si_sdr(ref * 0.5, ref) == 50.0       # scale invariant
    t0 = time.time(); r = sep.train_separator(data, work, 0, 0, steps=60, batch=4, log=lambda *a: None)
    assert r["step"] == 60 and r["loss_last_100"] < r["loss_first_100"], r
    assert os.path.exists(r["checkpoint"]) and "all_with_speech" in r["evaluation"]
    r2 = sep.train_separator(data, work, 0, 0, steps=5, batch=4, log=lambda *a: None); assert r2["step"] == 65           # resumes from the checkpoint
    print(f"separator OK: 60 steps in {time.time()-t0:.0f}s, loss {r['loss_first_100']:.3f} -> {r['loss_last_100']:.3f}, resumed to {r2['step']}")
