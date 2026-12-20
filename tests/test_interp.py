import json
import os
import tempfile

import numpy as np
import soundfile as sf
import torch

from voicelab_interp.model import Interpreter, loss_fn
from voicelab_interp.plan import build_plan
from voicelab_interp.units import SR, extract_units, normalize, speaker_reference


def synth(pitch=140.0, seconds=12.0, seed=0):
    rng = np.random.default_rng(seed)
    y = np.zeros(int(seconds * SR), np.float32)
    t = 0.3
    while t < seconds - 0.5:
        d = float(rng.uniform(0.12, 0.25))
        n = int(d * SR)
        a = int(t * SR)
        tt = np.arange(n) / SR
        f = pitch * (1 + 0.1 * np.sin(2 * np.pi * rng.uniform(1, 3) * tt))
        ph = 2 * np.pi * np.cumsum(f) / SR
        sig = sum(np.sin(k * ph) / k for k in range(1, 8)) * np.hanning(n)
        y[a:a + n] += (0.3 * sig).astype(np.float32)
        t += d + (float(rng.uniform(0.35, 0.6)) if rng.random() < 0.25 else 0.02)
    return y + 0.001 * rng.standard_normal(len(y)).astype(np.float32)


def test_units_find_syllables_and_pauses():
    tr = extract_units(synth())
    assert tr is not None and len(tr) > 15
    assert (tr.pause > 0).sum() >= 2
    assert np.all(tr.offset >= tr.onset)
    tonic, e_ref = speaker_reference([tr])
    assert 100 < tonic < 200
    n = normalize(tr, tonic, e_ref)
    assert n.content.shape == (len(tr), 10)
    assert abs(float(np.median(n.pitch[n.voiced > 0]))) < 2.0


def test_model_shapes_and_loss():
    m = Interpreter(n_spk=3)
    B, N, S = 4, 16, 24
    b = dict(content=np.random.randn(B, N, 10).astype(np.float32), mask=np.ones((B, N), bool),
             style=np.random.randn(B, S, 6).astype(np.float32), smask=np.ones((B, S), bool),
             spk=np.array([0, 1, 2, 0]))
    for k in ["length", "has_pause", "pause_len", "pitch", "slope", "voiced", "energy"]:
        b[k] = np.random.rand(B, N).astype(np.float32)
    out = m(*(torch.as_tensor(b[k]) for k in ("content", "mask", "style", "smask")), adv_lambda=0.3)
    loss, parts = loss_fn(out, b, 0.3)
    loss.backward()
    assert out["pitch"].shape == (B, N) and out["style"].shape == (B, 16)
    assert set(parts) >= {"length", "pause", "pitch", "energy", "adv"}


def test_plan_end_to_end():
    with tempfile.TemporaryDirectory() as d:
        m = Interpreter(n_spk=2)
        sc = {k: [0.0, 1.0] for k in ["length", "pause_len", "pitch", "slope", "energy"]}
        mp = os.path.join(d, "m.pt")
        torch.save({"model": m.state_dict(), "scaler": sc, "cfg": m.cfg, "names": ["a", "b"]}, mp)
        sf.write(os.path.join(d, "c.wav"), synth(120, seed=1), SR)
        sf.write(os.path.join(d, "s.wav"), synth(220, seed=2), SR)
        plan = build_plan(mp, os.path.join(d, "c.wav"), os.path.join(d, "s.wav"))
        assert 180 < plan["style_reference"]["tonic_hz"] < 260
        assert len(plan["units"]) > 15
        u = plan["units"][0]
        assert set(u) >= {"length_s", "pause_after_s", "pitch_hz", "energy_rel_db"}
        json.dumps(plan)
