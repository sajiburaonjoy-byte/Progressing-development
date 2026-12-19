"""Stage-1 voice conversion using MIT myshell-ai/OpenVoiceV2 with pre-conversion pitch register matching."""
import argparse
import json
import pathlib
import sys
import types
import numpy as np
import soundfile as sf
import librosa
import torch
from huggingface_hub import hf_hub_download

REPO_ID = "myshell-ai/OpenVoiceV2"
AUDIO_EXTS = {".wav", ".flac", ".mp3", ".m4a", ".ogg"}


def _patch_openvoice_runtime():
    if not hasattr(torch.jit, "script"):
        torch.jit.script = lambda fn, *a, **kw: fn
    _orig_torch_load = torch.load

    def _safe_torch_load(*args, **kwargs):
        kwargs.setdefault("weights_only", False)
        return _orig_torch_load(*args, **kwargs)

    torch.load = _safe_torch_load
    if "openvoice.text" not in sys.modules:
        _ov_txt = types.ModuleType("openvoice.text")
        _ov_txt.text_to_sequence = lambda *a, **kw: []
        sys.modules["openvoice.text"] = _ov_txt
    if "wavmark" not in sys.modules:
        _wm = types.ModuleType("wavmark")
        _wm.load_model = lambda *a, **kw: torch.nn.Identity()
        sys.modules["wavmark"] = _wm


def normalize_peak(wav: np.ndarray, target: float = 0.85) -> np.ndarray:
    wav = np.asarray(wav, dtype=np.float32)
    peak = float(np.max(np.abs(wav))) if wav.size else 0.0
    if peak > 1e-6:
        wav = wav * (target / peak)
    return np.clip(wav, -1.0, 1.0)


def estimate_median_f0(y: np.ndarray, sr: int = 22050) -> float:
    f0 = librosa.yin(y, fmin=65, fmax=420, sr=sr, frame_length=1024, hop_length=256)
    rms = librosa.feature.rms(y=y, frame_length=1024, hop_length=256)[0]
    n = min(len(f0), len(rms))
    f0, rms = f0[:n], rms[:n]
    thr = float(np.percentile(rms, 40)) if n else 0.0
    voiced = (f0 > 70) & (f0 < 400) & (rms > thr)
    if np.sum(voiced) < 10:
        return 0.0
    return float(np.median(f0[voiced]))


def find_speaker_wavs(audio_root: pathlib.Path, spk_name: str, limit: int = 5):
    paths = []
    spk_dir = audio_root / spk_name
    if spk_dir.is_dir():
        for p in sorted(spk_dir.rglob("*")):
            if p.suffix.lower() in AUDIO_EXTS:
                paths.append(p)
    if not paths and audio_root.exists():
        for p in sorted(audio_root.rglob("*")):
            if p.suffix.lower() in AUDIO_EXTS and spk_name in str(p):
                paths.append(p)
    return paths[:limit]


def prep_wav_22k(src_path: pathlib.Path, dst_path: pathlib.Path, max_sec: float = 12.0, sr: int = 22050):
    y, _ = librosa.load(str(src_path), sr=sr, mono=True)
    if max_sec and len(y) > int(sr * max_sec):
        y = y[:int(sr * max_sec)]
    y = normalize_peak(y, target=0.85)
    sf.write(str(dst_path), y, sr)
    return dst_path, y


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--audio", default="data/audio")
    ap.add_argument("--roles", default="data/roles.json")
    ap.add_argument("--out", default="out_openvoice")
    ap.add_argument("--tau", type=float, default=0.3)
    args = ap.parse_args()

    sr = 22050
    out_dir = pathlib.Path(args.out)
    tmp_dir = out_dir / "_tmp"
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir.mkdir(parents=True, exist_ok=True)

    audio_root = pathlib.Path(args.audio)
    roles_path = pathlib.Path(args.roles)
    src_spk = "speaker4"
    if roles_path.exists():
        roles = json.loads(roles_path.read_text(encoding="utf-8"))
        unseen = roles.get("unseen", [])
        if unseen:
            src_spk = unseen[0]

    cfg_path = hf_hub_download(repo_id=REPO_ID, filename="converter/config.json")
    ckpt_path = hf_hub_download(repo_id=REPO_ID, filename="converter/checkpoint.pth")

    _patch_openvoice_runtime()
    from openvoice.api import ToneColorConverter

    converter = ToneColorConverter(cfg_path, device="cpu")
    converter.watermark_model = None
    converter.add_watermark = lambda audio, message: audio
    converter.load_ckpt(ckpt_path)

    src_files = find_speaker_wavs(audio_root, src_spk, limit=1)
    if not src_files:
        raise SystemExit(f"No source audio found for {src_spk} under {audio_root}")
    src_wav, src_y = prep_wav_22k(src_files[0], tmp_dir / f"src_{src_spk}.wav", max_sec=12.0, sr=sr)
    src_f0 = estimate_median_f0(src_y, sr=sr)
    sf.write(str(out_dir / f"00_source_{src_spk}.wav"), src_y, sr)
    print(f"[OpenVoice V2] source={src_spk} median_f0={src_f0:.1f} Hz")

    report = {"source_speaker": src_spk, "source_median_f0_hz": round(src_f0, 1), "conversions": []}

    for idx, ref_spk in enumerate(("speaker2", "speaker3"), start=1):
        ref_raw = find_speaker_wavs(audio_root, ref_spk, limit=5)
        if not ref_raw:
            continue
        ref_prepped, ref_f0s = [], []
        for k, rp in enumerate(ref_raw):
            pw, ry = prep_wav_22k(rp, tmp_dir / f"{ref_spk}_{k}.wav", max_sec=20.0, sr=sr)
            ref_prepped.append(str(pw))
            rf0 = estimate_median_f0(ry, sr=sr)
            if rf0 > 0:
                ref_f0s.append(rf0)
        sf.write(str(out_dir / f"0{idx}_ref_{ref_spk}.wav"), sf.read(ref_prepped[0])[0], sr)

        ref_f0 = float(np.median(ref_f0s)) if ref_f0s else src_f0
        # Transpose source pitch register to match target speaker median F0 (capped to +/- 10 semitones)
        n_steps = 0.0
        if src_f0 > 40 and ref_f0 > 40:
            n_steps = float(np.clip(12.0 * np.log2(ref_f0 / src_f0), -10.0, 10.0))

        shifted_y = librosa.effects.pitch_shift(src_y, sr=sr, n_steps=n_steps) if abs(n_steps) >= 0.5 else src_y
        shifted_y = normalize_peak(shifted_y, target=0.85)
        shifted_wav = tmp_dir / f"src_shifted_to_{ref_spk}.wav"
        sf.write(str(shifted_wav), shifted_y, sr)

        src_se = converter.extract_se([str(shifted_wav)], se_save_path=str(tmp_dir / f"{src_spk}_to_{ref_spk}.pth"))
        tgt_se = converter.extract_se(ref_prepped, se_save_path=str(tmp_dir / f"{ref_spk}.pth"))
        print(f"[OpenVoice V2] {src_spk}->{ref_spk}: ref_f0={ref_f0:.1f} Hz | pitch_shift={n_steps:+.2f} st")

        for tau in (0.6, 0.9):
            tag = f"{tau:.1f}".replace(".", "p")
            out_wav = out_dir / f"0{idx + 2}_ov_{src_spk}_in_{ref_spk}_pitchmatch_tau{tag}.wav"
            converter.convert(
                audio_src_path=str(shifted_wav),
                src_se=src_se,
                tgt_se=tgt_se,
                output_path=str(out_wav),
                tau=tau,
            )
            y_out, sr_out = sf.read(str(out_wav))
            sf.write(str(out_wav), normalize_peak(y_out, target=0.85), sr_out)
            report["conversions"].append({
                "file": out_wav.name,
                "ref_speaker": ref_spk,
                "ref_median_f0_hz": round(ref_f0, 1),
                "pitch_shift_st": round(n_steps, 2),
                "tau": tau,
            })

    (out_dir / "OPEN_VOICE_REPORT.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("[OpenVoice V2] Done!", [c["file"] for c in report["conversions"]])


if __name__ == "__main__":
    main()
