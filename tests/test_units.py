"""UnitAE variants: residual levels and long units. python tests/test_units.py"""
import os, sys, tempfile
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from voicelab import nn
from voicelab.unitlab import UnitAE


def main():
    rng = np.random.default_rng(0); x = rng.normal(size=(8, 128, 64)).astype(np.float32); x[:, :, 32:] *= 0.3
    for kw in (dict(), dict(levels=3), dict(levels=3, unit_stride=4), dict(levels=2, smooth=0.3, unit_stride=2), dict(stride=2, unit_stride=2)):
        m = UnitAE(K=24, **kw); opt = nn.Adam(m.p); first = None
        for i in range(40):
            loss, l1, idx = m.loss(x); loss.backward(); opt.step(2e-3, clip=1.0); first = first or l1
        assert l1 < first, (kw, first, l1)
        z = m.encode(x).data; idxs, q = m.quantize_np(z); assert q.shape == z.shape and len(idxs) == kw.get("levels", 1), kw
        unit_duration = kw.get("stride", 1) * kw.get("unit_stride", 1)
        assert idxs[0].shape == (8, 128 // unit_duration), (kw, idxs[0].shape)
        u = m.units(x[:1, :100]); assert len(u) == 100, len(u)
        runs = np.diff(np.flatnonzero(np.r_[True, u[1:] != u[:-1], True]))
        assert runs.min() >= unit_duration, (kw, runs.min())
        decoded = m.decode_units(u)
        assert decoded.shape == (100, 64), (kw, decoded.shape)
        p = os.path.join(tempfile.mkdtemp(), "m.npz"); m.save(p, opt, 40, dict(mean=[0.0], std=[1.0]))
        m2 = UnitAE(K=24, **kw); opt2 = nn.Adam(m2.p); meta = m2.load(p, opt2)
        a, _ = m.quantize_np(z); b, _ = m2.quantize_np(m2.encode(x).data)
        assert all(np.array_equal(i, j) for i, j in zip(a, b)), "reloaded model differs"
        print(kw or "baseline", f"error {first:.3f} -> {l1:.3f}")
    print("units OK")


if __name__ == "__main__":
    main()
