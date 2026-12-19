"""Zero-training Stage-1 voice conversion using MIT-licensed myshell-ai/OpenVoiceV2."""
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
    """Patch all known OpenVoice V2 + modern PyTorch CPU incompatibilities upfront."""
    # 1. Newer PyTorch removed/deprecated torch.jit.script
    if not hasattr(torch.jit, "script"):
        torch.jit.script = lambda fn, *a, **kw: fn

    # 2. Newer PyTorch defaults torch.load(weights_only=True), breaking legacy .pth ckpts
    _orig_torch_load = torch.load

    def _safe_torch_load(*args, **kwargs):
        kwargs.setdefault("weights_only", False)
        return _orig_torch_load(*args, **kwargs)

    torch.load = _safe_torch_load

    # 3. Skip unused Chinese/English text cleaners (cn2an, pypinyin, etc.)
    if "openvoice.text" not in sys.modules:
        _ov_txt = types.ModuleType("openvoice.text")
        _ov_txt.text_to_sequence = lambda *a, **kw: []
        sys.modules["openvoice.text"] = _ov_txt

    # 4. Skip optional wavmark watermarking module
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


def find_speaker_wavs(audio_root: pathlib.Path, spk_name: str, limit: int = 3):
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
    return dst_path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--audio", default="data/audio")
    ap.add_argument("--roles", default="data/roles.json")
    ap.add_argument("--out", default="out_openvoice")
    ap.add_argument("--tau", type=float, default=0.3)
    args = ap.parse_args()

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

    print(f"[OpenVoice V2] torch={torch.__version__} | audio_root={audio_root} (exists={audio_root.exists()})")
    if audio_root.exists():
        print("[OpenVoice V2] audio entries:", sorted(p.name for p in audio_root.iterdir())[:20])

    print(f"[OpenVoice V2] Downloading MIT converter from {REPO_ID}...")
    cfg_path = hf_hub_download(repo_id=REPO_ID, filename="converter/config.json")
    ckpt_path = hf_hub_download(repo_id=REPO_ID, filename="converter/checkpoint.pth")

    _patch_openvoice_runtime()
    from openvoice.api import ToneColorConverter

    converter = ToneColorConverter(cfg_path, device="cpu")
    converter.watermark_model = None
    converter.add_watermark = lambda audio, message: audio
    converter.load_ckpt(ckpt_path)
    print("[OpenVoice V2] Converter loaded OK!")

    src_files = find_speaker_wavs(audio_root, src_spk, limit=1)
    if not src_files:
        raise SystemExit(f"No source audio found for {src_spk} under {audio_root}")
    src_wav = prep_wav_22k(src_files[0], tmp_dir / f"src_{src_spk}.wav", max_sec=12.0)
    sf.write(str(out_dir / f"00_source_{src_spk}.wav"), sf.read(str(src_wav))[0], 22050)

    print(f"[OpenVoice V2] Extracting source embedding from {src_files[0].name}...")
    src_se = converter.extract_se([str(src_wav)], se_save_path=str(tmp_dir / f"{src_spk}.pth"))

    for idx, ref_spk in enumerate(("speaker2", "speaker3"), start=1):
        ref_raw = find_speaker_wavs(audio_root, ref_spk, limit=3)
        if not ref_raw:
            print(f"[OpenVoice V2] Skipping {ref_spk}: no audio found")
            continue
        ref_prepped = []
        for k, rp in enumerate(ref_raw):
            ref_prepped.append(str(prep_wav_22k(rp, tmp_dir / f"{ref_spk}_{k}.wav", max_sec=15.0)))
        sf.write(str(out_dir / f"0{idx}_ref_{ref_spk}.wav"), sf.read(ref_prepped[0])[0], 22050)

        print(f"[OpenVoice V2] Converting {src_spk} -> {ref_spk} using {len(ref_prepped)} ref clip(s)...")
        tgt_se = converter.extract_se(ref_prepped, se_save_path=str(tmp_dir / f"{ref_spk}.pth"))
        out_wav = out_dir / f"0{idx + 2}_openvoice_{src_spk}_in_{ref_spk}.wav"
        converter.convert(
            audio_src_path=str(src_wav),
            src_se=src_se,
            tgt_se=tgt_se,
            output_path=str(out_wav),
            tau=args.tau,
        )
        y_out, sr_out = sf.read(str(out_wav))
        sf.write(str(out_wav), normalize_peak(y_out, target=0.85), sr_out)
        print(f"[OpenVoice V2] Saved {out_wav.name} (sr={sr_out}, dur={len(y_out)/sr_out:.2f}s)")

    summary = {
        "model": REPO_ID,
        "license": "MIT",
        "source_speaker": src_spk,
        "tau": args.tau,
        "files": sorted(p.name for p in out_dir.glob("*.wav")),
    }
    (out_dir / "OPEN_VOICE_REPORT.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("[OpenVoice V2] Done!", summary["files"])


if __name__ == "__main__":
    main()
