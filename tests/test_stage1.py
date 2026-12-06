"""End-to-end check: video -> flac ingest, stage-1 training (resume), held-out evaluation, listening samples.
python tests/test_stage1.py"""
import json, os, subprocess, sys, tempfile
import numpy as np
from scipy.io import wavfile
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from voicelab import ingest, stage1

SR = 16000


def fake_speech(f0, shift, seconds, seed):
    rng = np.random.default_rng(seed); out = []
    while sum(len(o) for o in out) < seconds * SR:
        n = int(rng.uniform(0.12, 0.3) * SR); t = np.arange(n) / SR
        if rng.random() < 0.2:
            out.append(rng.normal(0, 0.003, int(rng.uniform(0.15, 0.4) * SR))); continue
        if rng.random() < 0.25:
            out.append(np.convolve(rng.normal(0, 0.15, n), [1, -0.9], "same") * np.hanning(n)); continue
        F1, F2 = rng.choice([300, 500, 700]) * shift, rng.choice([900, 1500, 2200]) * shift
        y = sum((np.exp(-((h * f0 - F1) / 150) ** 2) + 0.6 * np.exp(-((h * f0 - F2) / 250) ** 2) + 0.02) * np.sin(2 * np.pi * h * f0 * t) for h in range(1, 30) if h * f0 < 5000)
        out.append(y * np.hanning(n) * 0.2)
    y = np.concatenate(out)[:seconds * SR]
    return y / np.abs(y).max() * 0.6


def main():
    tmp = tempfile.mkdtemp(); media = os.path.join(tmp, "media"); aud = os.path.join(tmp, "audio")
    for i, (f0, sh) in enumerate([(110, 1.0), (130, 1.05), (160, 0.95), (200, 1.1), (240, 0.9), (95, 1.0)]):
        d = os.path.join(media, f"spk{i}"); os.makedirs(d)
        w = os.path.join(tmp, f"s{i}.wav"); wavfile.write(w, SR, (fake_speech(f0, sh, 40, i) * 32767).astype(np.int16))
        subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-f", "lavfi", "-i", "color=c=blue:s=64x64:d=40:r=5", "-i", w,
                        "-shortest", "-c:v", "mpeg4", "-c:a", "aac", os.path.join(d, "clip.mp4")], check=True)
    ingest.ingest(media, aud, seg=25)
    n_flac = sum(f.endswith(".flac") for _, _, fs in os.walk(aud) for f in fs)
    assert n_flac >= 12, n_flac
    ingest.ingest(media, aud, seg=25)
    assert sum(f.endswith(".flac") for _, _, fs in os.walk(aud) for f in fs) == n_flac, "ingest must skip finished files"
    work, out = os.path.join(tmp, "work"), os.path.join(tmp, "out")
    probe = stage1.Data(aud, work, denoise=0, log=lambda *a: None)
    for fi in range(len(probe.files)):
        active = np.flatnonzero(probe.win["train"][:, 0] == fi)
        if len(active):
            # The stable per-file spectral envelope is removed from the representation.
            sample = probe.get(fi, int(probe.win["train"][active[0], 1]), np.zeros(64), np.ones(64))
            assert np.isfinite(sample).all()
    stage1.main(["--audio", aud, "--work", work, "--out", out, "--steps", "250", "--K", "32", "--samples", "2"])
    st = json.load(open(os.path.join(work, "state.json")))
    assert st["held"] and st["train"], st
    stage1.main(["--audio", aud, "--work", work, "--out", out, "--steps", "250", "--K", "32", "--samples", "2"])
    rep = json.load(open(os.path.join(out, "report.json")))
    assert rep["step"] == 500, rep["step"]
    assert rep["train"]["error"] < rep["train"]["no_information_baseline"], rep
    assert "unseen" in rep and "speaker_leak" in rep and len(rep["noise"]) == 6, rep
    assert rep["speaker_leak"] < 0.45, rep["speaker_leak"]  # synthetic multi-speaker identity-leak guard
    wavs = os.listdir(os.path.join(out, "samples"))
    assert len(wavs) >= 10 and any("unseen" in w for w in wavs), wavs
    assert any("5_autonomous_synthesis" in w for w in wavs), wavs
    print("stage1 OK", {k: rep[k] for k in ("step", "units_used", "speaker_leak")}, rep["train"], rep["unseen"])


if __name__ == "__main__":
    main()
