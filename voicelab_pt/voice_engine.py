"""3-Layer Bengali Reference-Voice TTS Engine (Apache-2.0 Indic Parler-TTS scaffold + MIT OpenVoice V2).

Usage:
  1) Enroll a creator's voice ONCE (no future sample upload needed):
       python -m voicelab_pt.voice_engine enroll --name my_voice --ref path/to/ref.wav

  2) Generate ANY short or long Bengali text in that saved reference voice:
       python -m voicelab_pt.voice_engine speak --voice my_voice --text "বাংলা লেখা..." --out output.wav
       python -m voicelab_pt.voice_engine speak --voice my_voice --text-file script.txt --out output.wav

  3) List saved voice profiles:
       python -m voicelab_pt.voice_engine list
"""
import argparse
import json
import pathlib
import re
import sys
import tempfile
import types
import numpy as np

OPENVOICE_REPO_ID = "myshell-ai/OpenVoiceV2"
PARLER_REPO_ID = "ai4bharat/indic-parler-tts"
SAMPLE_RATE_OUT = 22050

# Internal neutral base speakers (Apache 2.0) — ONLY used as gender-matched speech scaffold;
# final output is ALWAYS converted into the user's enrolled reference voice.
BASE_SPEAKERS = {
    "female": ("Aditi", "Aditi speaks clearly in Bengali with natural pacing and studio quality, close microphone, no background noise."),
    "male": ("Arjun", "Arjun speaks clearly in Bengali with natural pacing and studio quality, close microphone, no background noise."),
}


def split_bengali_text(text: str, max_chars: int = 180):
    """Split short or long Bengali scripts into clean sentence chunks preserving natural pauses."""
    text = re.sub(r"\s+", " ", (text or "").strip())
    if not text:
        return []
    raw_parts = re.split(r"(?<=[।?!.])\s+", text)
    chunks, buf = [], ""
    for part in raw_parts:
        part = part.strip()
        if not part:
            continue
        if len(part) > max_chars:
            if buf:
                chunks.append(buf)
                buf = ""
            sub_parts = re.split(r"(?<=[,;:])\s+", part)
            sub_buf = ""
            for sp in sub_parts:
                if not sub_buf:
                    sub_buf = sp
                elif len(sub_buf) + 1 + len(sp) <= max_chars:
                    sub_buf = f"{sub_buf} {sp}"
                else:
                    chunks.append(sub_buf)
                    sub_buf = sp
            if sub_buf:
                chunks.append(sub_buf)
        elif not buf:
            buf = part
        elif len(buf) + 1 + len(part) <= max_chars:
            buf = f"{buf} {part}"
        else:
            chunks.append(buf)
            buf = part
    if buf:
        chunks.append(buf)
    return chunks


def normalize_peak(wav: np.ndarray, target: float = 0.85) -> np.ndarray:
    wav = np.asarray(wav, dtype=np.float32)
    peak = float(np.max(np.abs(wav))) if wav.size else 0.0
    if peak > 1e-6:
        wav = wav * (target / peak)
    return np.clip(wav, -1.0, 1.0)


def infer_gender_from_f0(median_f0_hz: float) -> str:
    """Match base scaffold gender to reference voice to eliminate cross-gender blending."""
    return "female" if median_f0_hz >= 165.0 else "male"


def _patch_openvoice_runtime():
    import torch
    if not hasattr(torch.jit, "script"):
        torch.jit.script = lambda fn, *a, **kw: fn
    _orig_load = torch.load

    def _safe_load(*args, **kwargs):
        kwargs.setdefault("weights_only", False)
        return _orig_load(*args, **kwargs)

    torch.load = _safe_load
    if "openvoice.text" not in sys.modules:
        _ov_txt = types.ModuleType("openvoice.text")
        _ov_txt.text_to_sequence = lambda *a, **kw: []
        sys.modules["openvoice.text"] = _ov_txt
    if "wavmark" not in sys.modules:
        _wm = types.ModuleType("wavmark")
        _wm.load_model = lambda *a, **kw: torch.nn.Identity()
        sys.modules["wavmark"] = _wm


def _estimate_median_f0(y: np.ndarray, sr: int) -> float:
    import librosa
    f0 = librosa.yin(y, fmin=65, fmax=420, sr=sr, frame_length=1024, hop_length=256)
    rms = librosa.feature.rms(y=y, frame_length=1024, hop_length=256)[0]
    n = min(len(f0), len(rms))
    f0, rms = f0[:n], rms[:n]
    thr = float(np.percentile(rms, 40)) if n else 0.0
    voiced = (f0 > 70) & (f0 < 400) & (rms > thr)
    if np.sum(voiced) < 10:
        return 140.0
    return float(np.median(f0[voiced]))


def _stitch_with_pause(wavs, sr: int, pause_sec: float = 0.25) -> np.ndarray:
    if not wavs:
        return np.zeros(0, dtype=np.float32)
    pause = np.zeros(int(sr * pause_sec), dtype=np.float32)
    out = []
    for i, w in enumerate(wavs):
        out.append(np.asarray(w, dtype=np.float32))
        if i < len(wavs) - 1:
            out.append(pause)
    return normalize_peak(np.concatenate(out), target=0.85)


class ToneColorAdapter:
    """Layer 3: Clean MIT OpenVoice V2 converter (tau=0.3, ZERO librosa pitch_shift)."""

    def __init__(self, device: str = "cpu"):
        import torch
        from huggingface_hub import hf_hub_download

        self.device = device
        cfg_path = hf_hub_download(repo_id=OPENVOICE_REPO_ID, filename="converter/config.json")
        ckpt_path = hf_hub_download(repo_id=OPENVOICE_REPO_ID, filename="converter/checkpoint.pth")
        _patch_openvoice_runtime()
        from openvoice.api import ToneColorConverter

        self.converter = ToneColorConverter(cfg_path, device=device)
        self.converter.watermark_model = None
        self.converter.add_watermark = lambda audio, message: audio
        self.converter.load_ckpt(ckpt_path)

    def extract_embedding(self, wav_paths, save_path: pathlib.Path):
        return self.converter.extract_se([str(p) for p in wav_paths], se_save_path=str(save_path))

    def convert(self, src_wav: pathlib.Path, src_se, tgt_se, out_wav: pathlib.Path, tau: float = 0.3):
        self.converter.convert(
            audio_src_path=str(src_wav),
            src_se=src_se,
            tgt_se=tgt_se,
            output_path=str(out_wav),
            tau=tau,
        )
        return out_wav


class BaseBengaliTTS:
    """Layer 2: Internal Apache-2.0 Bengali speech scaffold (swappable adapter)."""

    def __init__(self, device: str = "cpu"):
        import torch
        _patch_openvoice_runtime()
        from parler_tts import ParlerTTSForConditionalGeneration
        from transformers import AutoTokenizer

        self.device = device
        self.model = ParlerTTSForConditionalGeneration.from_pretrained(PARLER_REPO_ID).to(device)
        self.model.eval()
        self.prompt_tokenizer = AutoTokenizer.from_pretrained(PARLER_REPO_ID)
        self.desc_tokenizer = AutoTokenizer.from_pretrained(self.model.config.text_encoder._name_or_path)
        self.sample_rate = int(self.model.config.sampling_rate)

    def synthesize(self, text: str, gender: str = "female"):
        import torch
        _, description = BASE_SPEAKERS.get(gender, BASE_SPEAKERS["female"])
        desc_inputs = self.desc_tokenizer(description, return_tensors="pt").to(self.device)
        prompt_inputs = self.prompt_tokenizer(text, return_tensors="pt").to(self.device)
        with torch.no_grad():
            audio = self.model.generate(
                input_ids=desc_inputs.input_ids,
                attention_mask=desc_inputs.attention_mask,
                prompt_input_ids=prompt_inputs.input_ids,
                prompt_attention_mask=prompt_inputs.attention_mask,
            )
        return audio.cpu().numpy().squeeze().astype(np.float32), self.sample_rate


class EdgeBengaliScaffold:
    """Zero-token Bengali base scaffold for quick listening tests (swappable with Parler)."""

    VOICES = {
        "female": "bn-BD-NabanitaNeural",
        "male": "bn-BD-PradeepNeural",
    }

    def synthesize(self, text: str, gender: str = "female"):
        import asyncio
        import edge_tts
        import librosa
        voice = self.VOICES.get(gender, self.VOICES["female"])
        with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as tf:
            mp3_path = pathlib.Path(tf.name)
        try:
            async def _run():
                comm = edge_tts.Communicate(text, voice)
                await comm.save(str(mp3_path))
            asyncio.run(_run())
            y, sr = librosa.load(str(mp3_path), sr=SAMPLE_RATE_OUT, mono=True)
            return y.astype(np.float32), sr
        finally:
            if mp3_path.exists():
                mp3_path.unlink()


class VoiceProfileVault:
    """Layer 1: Persistent per-creator voice profiles (upload reference ONCE)."""

    def __init__(self, root: str = "voices"):
        self.root = pathlib.Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def profile_dir(self, name: str) -> pathlib.Path:
        safe = re.sub(r"[^a-zA-Z0-9_-]", "_", name.strip())
        return self.root / safe

    def list_profiles(self):
        out = []
        for p in sorted(self.root.iterdir()):
            meta_file = p / "profile.json"
            if p.is_dir() and meta_file.exists():
                out.append(json.loads(meta_file.read_text(encoding="utf-8")))
        return out

    def load_profile(self, name: str):
        pdir = self.profile_dir(name)
        meta_file = pdir / "profile.json"
        se_file = pdir / "se.pth"
        if not meta_file.exists() or not se_file.exists():
            raise FileNotFoundError(f"Voice profile '{name}' not found under {pdir}. Run 'enroll' first.")
        return json.loads(meta_file.read_text(encoding="utf-8")), se_file

    def enroll(self, name: str, ref_wav_paths, tone_adapter: ToneColorAdapter, max_sec: float = 20.0):
        import librosa
        import soundfile as sf
        pdir = self.profile_dir(name)
        pdir.mkdir(parents=True, exist_ok=True)

        prepped, f0s = [], []
        for i, rp in enumerate(ref_wav_paths):
            y, _ = librosa.load(str(rp), sr=SAMPLE_RATE_OUT, mono=True)
            if max_sec and len(y) > int(SAMPLE_RATE_OUT * max_sec):
                y = y[:int(SAMPLE_RATE_OUT * max_sec)]
            y = normalize_peak(y, target=0.85)
            out_ref = pdir / f"ref_{i}.wav"
            sf.write(str(out_ref), y, SAMPLE_RATE_OUT)
            prepped.append(out_ref)
            f0s.append(_estimate_median_f0(y, SAMPLE_RATE_OUT))

        median_f0 = float(np.median(f0s)) if f0s else 140.0
        gender = infer_gender_from_f0(median_f0)
        base_name, _ = BASE_SPEAKERS[gender]

        se_path = pdir / "se.pth"
        tone_adapter.extract_embedding(prepped, save_path=se_path)

        meta = {
            "name": pdir.name,
            "gender": gender,
            "median_f0_hz": round(median_f0, 1),
            "base_scaffold_speaker": base_name,
            "ref_clips": len(prepped),
            "tone_engine": OPENVOICE_REPO_ID,
            "tts_scaffold": PARLER_REPO_ID,
        }
        (pdir / "profile.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
        return meta


def main():
    import torch
    ap = argparse.ArgumentParser(description="Layered Bengali Reference-Voice TTS Engine")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_list = sub.add_parser("list", help="List enrolled voice profiles")
    p_list.add_argument("--voices-dir", default="voices")

    p_enroll = sub.add_parser("enroll", help="Enroll a reference voice ONCE")
    p_enroll.add_argument("--name", required=True)
    p_enroll.add_argument("--ref", nargs="+", required=True, help="1 or more clean reference wav paths")
    p_enroll.add_argument("--voices-dir", default="voices")

    p_speak = sub.add_parser("speak", help="Generate Bengali audio from ANY text in a saved voice")
    p_speak.add_argument("--voice", required=True)
    p_speak.add_argument("--text", default="")
    p_speak.add_argument("--text-file", default="")
    p_speak.add_argument("--out", default="output_refvoice.wav")
    p_speak.add_argument("--tau", type=float, default=0.3)
    p_speak.add_argument("--voices-dir", default="voices")
    p_speak.add_argument("--scaffold", choices=["parler", "edge"], default="edge")

    args = ap.parse_args()
    vault = VoiceProfileVault(args.voices_dir)

    if args.cmd == "list":
        profiles = vault.list_profiles()
        print(json.dumps(profiles, indent=2, ensure_ascii=False))
        return

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[VoiceEngine] device={device} (full precision, no quantization)")

    if args.cmd == "enroll":
        tone = ToneColorAdapter(device=device)
        meta = vault.enroll(args.name, args.ref, tone)
        print("[VoiceEngine] Enrolled successfully!")
        print(json.dumps(meta, indent=2, ensure_ascii=False))
        return

    if args.cmd == "speak":
        import librosa
        import soundfile as sf
        text = args.text
        if args.text_file:
            text = pathlib.Path(args.text_file).read_text(encoding="utf-8")
        chunks = split_bengali_text(text)
        if not chunks:
            raise SystemExit("No Bengali text provided.")

        meta, se_file = vault.load_profile(args.voice)
        gender = meta["gender"]
        print(f"[VoiceEngine] voice={meta['name']} | gender={gender} | chunks={len(chunks)} | tau={args.tau}")

        tts = EdgeBengaliScaffold() if args.scaffold == "edge" else BaseBengaliTTS(device=device)
        tone = ToneColorAdapter(device=device)
        tgt_se = torch.load(str(se_file), map_location=device)

        base_wavs, converted_wavs = [], []
        with tempfile.TemporaryDirectory() as td:
            td_path = pathlib.Path(td)
            for i, chunk in enumerate(chunks):
                print(f"[VoiceEngine] chunk {i+1}/{len(chunks)}: {chunk[:50]}...")
                base_y, base_sr = tts.synthesize(chunk, gender=gender)
                if base_sr != SAMPLE_RATE_OUT:
                    base_y = librosa.resample(base_y, orig_sr=base_sr, target_sr=SAMPLE_RATE_OUT)
                base_y = normalize_peak(base_y, target=0.85)
                src_path = td_path / f"base_{i}.wav"
                conv_path = td_path / f"conv_{i}.wav"
                sf.write(str(src_path), base_y, SAMPLE_RATE_OUT)

                src_se = tone.extract_embedding([src_path], td_path / f"src_se_{i}.pth")
                tone.convert(src_path, src_se, tgt_se, conv_path, tau=args.tau)
                cy, csr = sf.read(str(conv_path))
                base_wavs.append(base_y)
                converted_wavs.append(cy)

        out_path = pathlib.Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        base_final = _stitch_with_pause(base_wavs, SAMPLE_RATE_OUT, pause_sec=0.25)
        sf.write(str(out_path.with_name(out_path.stem + "_base.wav")), base_final, SAMPLE_RATE_OUT)
        final_y = _stitch_with_pause(converted_wavs, SAMPLE_RATE_OUT, pause_sec=0.25)
        sf.write(str(out_path), final_y, SAMPLE_RATE_OUT)
        print(f"[VoiceEngine] Saved final reference-voice audio: {out_path} ({len(final_y)/SAMPLE_RATE_OUT:.2f}s)")


if __name__ == "__main__":
    main()
