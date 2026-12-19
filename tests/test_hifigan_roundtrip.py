"""Zero-training verification: real_wav -> SpeechT5 Slaney log10 mel -> SpeechT5HifiGan -> wav."""
import pathlib
import numpy as np
import soundfile as sf
import torch

from voicelab_pt.audio_pt import SR, wav_to_logmel
from voicelab_pt.pretrained_vocoder import PretrainedHiFiGAN


def run_roundtrip(input_wav: str, output_wav: str = "out_pt/roundtrip_hifigan.wav"):
    y, sr = sf.read(input_wav, dtype="float32")
    if y.ndim > 1:
        y = y.mean(axis=1)
    if sr != SR:
        n_out = int(round(len(y) * SR / float(sr)))
        y = np.interp(np.linspace(0, len(y) - 1, n_out), np.arange(len(y)), y).astype(np.float32)
    mel = torch.from_numpy(wav_to_logmel(y)).unsqueeze(0)
    voc = PretrainedHiFiGAN()
    out = voc.render(mel).squeeze(0).numpy()
    pk = float(np.abs(out).max())
    if pk > 1e-4:
        out = out * (0.85 / pk)
    out_p = pathlib.Path(output_wav)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(out_p), out, SR)
    print(f"Roundtrip saved: {out_p} | dur={len(out)/SR:.2f}s | mel_range=[{float(mel.min()):.2f}, {float(mel.max()):.2f}]")


if __name__ == "__main__":
    import sys
    run_roundtrip(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else "out_pt/roundtrip_hifigan.wav")
