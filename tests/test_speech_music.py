"""speech-over-music: mixing accuracy, determinism, and the clean-target training path (no network, no real data needed)."""
import os, sys, tempfile
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from voicelab import speech_music as sm, audio
from voicelab.handler import synth
from voicelab.unitlab import UnitAE
from voicelab import nn

rng = np.random.default_rng(0)
y = synth.procedural("speech", 20 * audio.SR, rng).astype(np.float32)
y = y / np.abs(y).max() * 0.5

# 1. requested speech-to-music ratio is met (fixed 10 dB, one segment per 15 s)
m, mean_snr = sm.mix(y, 123, (), (10.0, 10.0))
assert len(m) == len(y) and abs(mean_snr - 10.0) < 1e-6
got = sm.measured_snr(y, m); assert abs(got - 10.0) < 1.5, got
# 2. deterministic per seed, different for another seed
m2, _ = sm.mix(y, 123, (), (10.0, 10.0)); m3, _ = sm.mix(y, 124, (), (10.0, 10.0))
assert np.array_equal(m, m2) and not np.array_equal(m, m3)
# 3. range is respected per segment
_, snrs = sm.music_bed(60 * audio.SR, 5, (), (3.0, 25.0)); assert len(snrs) == 4 and all(3 <= s <= 25 for s in snrs)
# 4. real clip folder is used when present
with tempfile.TemporaryDirectory() as d:
    audio.write_wav(os.path.join(d, "a.wav"), synth.procedural("music", 5 * audio.SR, rng).astype(np.float32) * 0.3)
    fs = sm.music_files(d); assert len(fs) == 1
    mm, _ = sm.mix(y, 7, fs, (8.0, 8.0)); assert abs(sm.measured_snr(y, mm) - 8.0) < 1.5
# 5. clean-target loss: input with music, target clean; loss path runs, backprops, and a few steps reduce it
T = 64; r = np.random.default_rng(1)
clean = r.normal(size=(4, T, 64)).astype(np.float32); noisy = clean + 0.5 * r.normal(size=clean.shape).astype(np.float32)
model = UnitAE(K=16, unit_stride=4, levels=1); opt = nn.Adam(model.p)
first = None
for i in range(40):
    loss, l1, _ = model.loss(noisy, target=clean); loss.backward(); opt.step(1e-3, clip=1.0)
    first = l1 if first is None else first
assert l1 < first, (first, l1)
from voicelab import stage1
with tempfile.TemporaryDirectory() as d:
    os.makedirs(os.path.join(d, "a")); os.makedirs(os.path.join(d, "b")); open(os.path.join(d, "b", ".asis"), "w").close()
    assert stage1.file_denoise(os.path.join(d, "a", "x.flac"), 1.0) == 1.0 and stage1.file_denoise(os.path.join(d, "b", "x.flac"), 1.0) == 0.0
print(f"speech_music OK: measured {got:.1f} dB for 10 dB request, clean-target L1 {first:.3f} -> {l1:.3f}")
