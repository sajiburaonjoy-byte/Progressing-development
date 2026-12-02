"""C++ core: PCM read/write is bit exact; streaming log-mel equals voicelab.audio.log_mel for any chunking; speed report.
python tests/test_native.py"""
import os, sys, tempfile, time
import numpy as np
from scipy.io import wavfile
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from voicelab import audio, native


def main():
    if not native.available():
        print("native core unavailable (no g++): skipped"); return
    rng = np.random.default_rng(0); n = 16000 * 40
    t = np.arange(n) / 16000
    y = (0.3 * np.sin(2 * np.pi * 220 * t) * (1 + np.sin(2 * np.pi * 3 * t)) + 0.05 * rng.normal(size=n))
    pcm = np.clip(y * 32767, -32768, 32767).astype(np.int16)
    d = tempfile.mkdtemp(); p = os.path.join(d, "a.wav")
    native.write_pcm(p, pcm); sr, back = wavfile.read(p); assert sr == 16000 and np.array_equal(back, pcm), "write is not bit exact"
    got, sr2 = native.read_pcm(p); assert sr2 == 16000 and np.array_equal(got, pcm), "read is not bit exact"
    wavfile.write(os.path.join(d, "s.wav"), 16000, np.stack([pcm, pcm // 2], 1)); g2, _ = native.read_pcm(os.path.join(d, "s.wav"))
    assert np.abs(g2.astype(int) - (pcm.astype(int) + pcm.astype(int) // 2) // 2).max() <= 1, "stereo mixdown"
    ref = audio.log_mel(pcm / 32768.0)
    for sizes in ([16000], [1, 7, 300, 4000, 12345], [256]):
        s = native.LogMelStream(); outs = []; i = 0; k = 0
        while i < len(pcm):
            c = sizes[k % len(sizes)]; outs.append(s.push(pcm[i:i + c])); i += c; k += 1
        outs.append(s.flush()); m = np.concatenate(outs)
        assert m.shape == ref.shape, (m.shape, ref.shape)
        err = np.abs(m - ref).max(); assert err < 2e-3, ("stream differs", sizes[:3], err)
    t0 = time.time(); audio.log_mel(pcm / 32768.0); tn = time.time() - t0
    s = native.LogMelStream(); t0 = time.time(); s.push(pcm); s.flush(); tc = time.time() - t0
    print(f"native OK: bit-exact PCM I/O, streaming log-mel max diff {err:.1e}; 40 s of audio: NumPy {tn*1000:.0f} ms, C++ {tc*1000:.0f} ms")


if __name__ == "__main__":
    main()
