import os
import tempfile
import numpy as np
from scipy.io import wavfile
from voicelab import audio
from voicelab.stage1 import mel_long, load_file
from voicelab.unitlab import UnitAE

def main():
    sr = audio.SR
    t = np.arange(sr * 2, dtype=np.float64) / sr
    y = 0.2 * np.sin(2 * np.pi * 220 * t) + 0.05 * np.sin(2 * np.pi * 440 * t)
    with tempfile.TemporaryDirectory() as d:
        wav = os.path.join(d, "voice.wav")
        wavfile.write(wav, sr, (y * 32767).astype(np.int16))
        cache = os.path.join(d, "cache")
        outputs = {}
        for bins in (64, 128, 256):
            mel = mel_long(y, bins)
            assert mel.ndim == 2 and mel.shape[1] == bins, (bins, mel.shape)
            loaded, act, off, quality = load_file(wav, cache, 0.0, bins)
            assert loaded.shape == mel.shape
            model = UnitAE(n_mels=bins, K=8)
            loss, l1, idx = model.loss(loaded[:128][None])
            assert np.isfinite(loss.data).all()
            assert idx.shape[1] == model.encode(loaded[:128][None]).data.shape[1]
            outputs[bins] = float(l1)
        assert len([n for n in os.listdir(cache) if n.endswith(".npz")]) == 3
    print("resolution tests PASS", outputs)

if __name__ == "__main__":
    main()
