"""Stage-1 PyTorch CPU trainer: ContentStyleAE (RVQ+GRL) + NeuralVocoderPT (NSF-Lite)."""
import argparse
import json
import pathlib
import random
import time
import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F

from voicelab_pt.audio_pt import SR, HOP, extract_features, wav_to_logmel
from voicelab_pt.content_ae import ContentStyleAE
from voicelab_pt.vocoder_pt import NeuralVocoderPT, MultiResSTFTLoss


def load_wav_16k(path: pathlib.Path, max_sec: float = 12.0) -> np.ndarray:
    y, sr = sf.read(str(path), dtype="float32", always_2d=False)
    if y.ndim > 1:
        y = y.mean(axis=1)
    if sr != SR:
        # Simple linear resample fallback (CPU safe, no librosa required)
        n_out = int(round(len(y) * SR / float(sr)))
        if n_out < 1:
            return np.zeros(0, dtype=np.float32)
        y = np.interp(np.linspace(0, len(y) - 1, n_out), np.arange(len(y)), y).astype(np.float32)
    if max_sec and len(y) > int(SR * max_sec):
        y = y[:int(SR * max_sec)]
    peak = float(np.abs(y).max())
    if peak > 1e-4:
        y = y / max(peak, 1.0) * 0.95
    return y


def quick_f0_and_energy(y: np.ndarray, n_frames: int):
    """Fast autocorrelation F0 estimate (Hz) + normalized RMS energy aligned to HOP."""
    win = 1024
    f0 = np.zeros(n_frames, dtype=np.float32)
    en = np.zeros(n_frames, dtype=np.float32)
    min_lag = SR // 420
    max_lag = SR // 65
    for i in range(n_frames):
        s = i * HOP
        seg = y[s:s + win]
        if len(seg) < win:
            seg = np.pad(seg, (0, win - len(seg)))
        rms = float(np.sqrt(np.mean(seg ** 2) + 1e-10))
        en[i] = rms
        if rms < 0.01:
            continue
        seg_c = seg - seg.mean()
        ac = np.correlate(seg_c, seg_c, mode="full")[win - 1:]
        if ac[0] <= 1e-8:
            continue
        ac /= ac[0]
        if max_lag < len(ac):
            sub = ac[min_lag:max_lag]
            lag = int(np.argmax(sub)) + min_lag
            if ac[lag] > 0.35:
                f0[i] = SR / float(lag)
    # Smooth voiced F0 to eliminate robotic pitch-jitter buzz
    f0_smooth = f0.copy()
    for i in range(len(f0)):
        if f0[i] > 20.0:
            win_vals = f0[max(0, i - 2):min(len(f0), i + 3)]
            v = win_vals[win_vals > 20.0]
            if len(v) >= 2:
                f0_smooth[i] = float(np.median(v))
    f0_s2 = f0_smooth.copy()
    for i in range(1, len(f0_smooth) - 1):
        if f0_smooth[i] > 20.0 and f0_smooth[i - 1] > 20.0 and f0_smooth[i + 1] > 20.0:
            f0_s2[i] = 0.25 * f0_smooth[i - 1] + 0.5 * f0_smooth[i] + 0.25 * f0_smooth[i + 1]
    f0 = f0_s2

    # Normalize energy and F0 (speaker-relative)
    en_log = np.log(np.maximum(en, 1e-5))
    en_norm = (en_log - en_log.mean()) / (en_log.std() + 1e-4)
    voiced = f0 > 20.0
    if voiced.any():
        med = float(np.median(f0[voiced]))
        f0_st = np.zeros_like(f0)
        f0_st[voiced] = 12.0 * np.log2(f0[voiced] / max(med, 50.0))
        f0_norm = np.clip(f0_st / 6.0, -3.0, 3.0)
    else:
        f0_norm = np.zeros_like(f0)
    return f0.astype(np.float32), f0_norm.astype(np.float32), en_norm.astype(np.float32)


def collect_clips(dirs, roles_path: pathlib.Path, max_per_spk: int = 80):
    roles = json.loads(roles_path.read_text(encoding="utf-8"))
    unseen_set = set(roles.get("unseen", []))
    excluded_set = set(roles.get("excluded", [])) | set(roles.get("situation", []))
    train_clips, unseen_clips = {}, {}
    for root in dirs:
        if not root.exists():
            continue
        for spk_dir in sorted(root.iterdir()):
            if not spk_dir.is_dir():
                continue
            spk = spk_dir.name
            if spk in excluded_set or spk.startswith(".") or ".situation" in spk:
                continue
            wavs = [p for p in sorted(spk_dir.rglob("*")) if p.suffix.lower() in (".wav", ".flac", ".ogg")]
            if not wavs:
                continue
            random.shuffle(wavs)
            wavs = wavs[:max_per_spk]
            bucket = unseen_clips if spk in unseen_set else train_clips
            bucket.setdefault(spk, []).extend(wavs)
    return train_clips, unseen_clips


def build_feature_cache(clips_by_spk):
    items = []
    for spk, paths in clips_by_spk.items():
        for p in paths:
            try:
                y = load_wav_16k(p, max_sec=10.0)
                if len(y) < SR * 1.2:
                    continue
                raw, norm, _, _ = extract_features(y)
                if raw.shape[0] < 36:
                    continue
                f0_hz, f0_norm, en_norm = quick_f0_and_energy(y, raw.shape[0])
                items.append({
                    "spk": spk,
                    "path": str(p),
                    "y": y,
                    "raw": raw,
                    "norm": norm,
                    "f0_hz": f0_hz,
                    "f0_norm": f0_norm,
                    "en_norm": en_norm,
                })
            except Exception:
                continue
    return items


def sample_batch(items, spk_to_id, batch_size=8, seg_frames=64):
    raw_b, norm_b, f0n_b, enn_b, spk_b = [], [], [], [], []
    for _ in range(batch_size):
        it = random.choice(items)
        T = it["raw"].shape[0]
        if T <= seg_frames:
            s = 0
            r = np.pad(it["raw"], ((0, seg_frames - T), (0, 0)), mode="edge")
            n = np.pad(it["norm"], ((0, seg_frames - T), (0, 0)), mode="edge")
            f0n = np.pad(it["f0_norm"], (0, seg_frames - T))
            enn = np.pad(it["en_norm"], (0, seg_frames - T))
        else:
            s = random.randint(0, T - seg_frames)
            r = it["raw"][s:s + seg_frames]
            n = it["norm"][s:s + seg_frames]
            f0n = it["f0_norm"][s:s + seg_frames]
            enn = it["en_norm"][s:s + seg_frames]
        raw_b.append(r); norm_b.append(n); f0n_b.append(f0n); enn_b.append(enn)
        spk_b.append(spk_to_id.get(it["spk"], 0))
    return (
        torch.from_numpy(np.stack(norm_b)),
        torch.from_numpy(np.stack(raw_b)),
        torch.from_numpy(np.stack(f0n_b)),
        torch.from_numpy(np.stack(enn_b)),
        torch.tensor(spk_b, dtype=torch.long),
    )


def sample_vocoder_batch(items, batch_size=4, seg_frames=32):
    mel_b, f0_b, wav_b = [], [], []
    seg_len = seg_frames * HOP
    for _ in range(batch_size):
        it = random.choice(items)
        T = it["raw"].shape[0]
        if T <= seg_frames:
            s = 0
            mel = np.pad(it["raw"], ((0, seg_frames - T), (0, 0)), mode="edge")
            f0 = np.pad(it["f0_hz"], (0, seg_frames - T))
            wav = np.pad(it["y"][:seg_len], (0, max(0, seg_len - len(it["y"]))))
        else:
            s = random.randint(0, T - seg_frames)
            mel = it["raw"][s:s + seg_frames]
            f0 = it["f0_hz"][s:s + seg_frames]
            ws = s * HOP
            wav = it["y"][ws:ws + seg_len]
            if len(wav) < seg_len:
                wav = np.pad(wav, (0, seg_len - len(wav)))
        mel_b.append(mel); f0_b.append(f0); wav_b.append(wav)
    return (
        torch.from_numpy(np.stack(mel_b)),
        torch.from_numpy(np.stack(f0_b)),
        torch.from_numpy(np.stack(wav_b)),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--audio", default="data/audio")
    ap.add_argument("--stream", default="data/_stream")
    ap.add_argument("--roles", default="data/roles.json")
    ap.add_argument("--out", default="out_pt")
    ap.add_argument("--ae-minutes", type=float, default=15.0)
    ap.add_argument("--voc-minutes", type=float, default=15.0)
    ap.add_argument("--codebook", type=int, default=256)
    ap.add_argument("--levels", type=int, default=2)
    args = ap.parse_args()

    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)

    out_dir = pathlib.Path(args.out)
    sample_dir = out_dir / "samples"
    ckpt_dir = out_dir / "ckpt"
    sample_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    train_clips, unseen_clips = collect_clips(
        [pathlib.Path(args.audio), pathlib.Path(args.stream)],
        pathlib.Path(args.roles),
        max_per_spk=90,
    )
    train_items = build_feature_cache(train_clips)
    unseen_items = build_feature_cache(unseen_clips)
    train_spks = sorted({it["spk"] for it in train_items})
    spk_to_id = {s: i for i, s in enumerate(train_spks)}
    print(f"Loaded train items={len(train_items)} ({len(train_spks)} speakers: {train_spks}) | unseen items={len(unseen_items)}")
    if not train_items:
        raise SystemExit("No training audio found!")

    # ---------- Phase A: ContentStyleAE (RVQ + GRL) ----------
    ae = ContentStyleAE(
        n_speakers=max(2, len(train_spks)),
        codebook_size=args.codebook,
        n_levels=args.levels,
    )
    opt_ae = torch.optim.AdamW(ae.parameters(), lr=2e-3, weight_decay=1e-4)
    t0 = time.time()
    ae_budget = args.ae_minutes * 60.0
    step_ae = 0
    last_recon, last_vq, last_adv_acc = 0.0, 0.0, 0.0
    while (time.time() - t0) < ae_budget:
        cmvn_b, raw_b, f0n_b, enn_b, spk_b = sample_batch(train_items, spk_to_id, batch_size=8, seg_frames=64)
        grl = min(0.5, step_ae / 400.0 * 0.5)
        pred_mel, codes, vq_loss, adv_logits, _ = ae(cmvn_b, raw_b, f0n_b, enn_b, grl_lambda=grl)
        recon_loss = F.l1_loss(pred_mel, raw_b)
        adv_loss = F.cross_entropy(adv_logits, spk_b)
        loss = recon_loss + 0.5 * vq_loss + 0.25 * adv_loss
        opt_ae.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(ae.parameters(), 2.0)
        opt_ae.step()
        step_ae += 1
        last_recon = float(recon_loss.item())
        last_vq = float(vq_loss.item())
        last_adv_acc = float((adv_logits.argmax(dim=-1) == spk_b).float().mean().item())
        if step_ae % 100 == 0:
            print(f"[AE step {step_ae}] recon={last_recon:.4f} vq={last_vq:.4f} spk_acc={last_adv_acc:.2f} elapsed={time.time()-t0:.0f}s")

    # Measure unseen reconstruction error
    ae.eval()
    unseen_err = None
    if unseen_items:
        errs = []
        with torch.no_grad():
            for it in unseen_items[:8]:
                c = torch.from_numpy(it["norm"]).unsqueeze(0)
                r = torch.from_numpy(it["raw"]).unsqueeze(0)
                f0n = torch.from_numpy(it["f0_norm"]).unsqueeze(0)
                enn = torch.from_numpy(it["en_norm"]).unsqueeze(0)
                pred, _, _, _, _ = ae(c, r, f0n, enn, grl_lambda=0.0)
                errs.append(float(F.l1_loss(pred, r).item()))
        unseen_err = float(np.mean(errs))

    torch.save({"ae": ae.state_dict(), "speakers": train_spks, "codebook": args.codebook, "levels": args.levels}, ckpt_dir / "content_ae.pt")

    # ---------- Phase B: NeuralVocoderPT (NSF-Lite) ----------
    voc = NeuralVocoderPT()
    stft_loss_fn = MultiResSTFTLoss()
    opt_voc = torch.optim.AdamW(voc.parameters(), lr=1e-3, weight_decay=1e-5)
    t1 = time.time()
    voc_budget = args.voc_minutes * 60.0
    step_voc = 0
    last_voc = 0.0
    while (time.time() - t1) < voc_budget:
        mel_b, f0_b, wav_b = sample_vocoder_batch(train_items, batch_size=4, seg_frames=32)
        pred_wav = voc(mel_b, f0_b)
        loss_v = stft_loss_fn(pred_wav, wav_b)
        opt_voc.zero_grad()
        loss_v.backward()
        torch.nn.utils.clip_grad_norm_(voc.parameters(), 2.0)
        opt_voc.step()
        step_voc += 1
        last_voc = float(loss_v.item())
        if step_voc % 100 == 0:
            print(f"[VOC step {step_voc}] stft_loss={last_voc:.4f} elapsed={time.time()-t1:.0f}s")

    torch.save({"vocoder": voc.state_dict()}, ckpt_dir / "vocoder_pt.pt")

    # ---------- Phase C: Generate Listening Samples ----------
    voc.eval()
    src = unseen_items[0] if unseen_items else train_items[0]
    sf.write(sample_dir / "00_unseen_original.wav", src["y"], SR)

    with torch.no_grad():
        c = torch.from_numpy(src["norm"]).unsqueeze(0)
        r = torch.from_numpy(src["raw"]).unsqueeze(0)
        f0_hz = torch.from_numpy(src["f0_hz"]).unsqueeze(0)
        f0n = torch.from_numpy(src["f0_norm"]).unsqueeze(0)
        enn = torch.from_numpy(src["en_norm"]).unsqueeze(0)

        # Self reconstruction through neural pipeline
        mel_self = ae.convert(c, r, f0n, enn)
        wav_self = voc(mel_self, f0_hz).squeeze(0).cpu().numpy()
        sf.write(sample_dir / "01_unseen_neural_recon.wav", wav_self, SR)

        # Cross-speaker conversion to speaker2 & speaker3
        for ref_name in ("speaker2", "speaker3"):
            ref_candidates = [it for it in train_items if it["spk"] == ref_name]
            if not ref_candidates:
                continue
            ref_it = ref_candidates[0]
            ref_mel = torch.from_numpy(ref_it["raw"]).unsqueeze(0)
            # Shift source pitch median smoothly toward reference speaker median
            src_v = src["f0_hz"][src["f0_hz"] > 20]
            ref_v = ref_it["f0_hz"][ref_it["f0_hz"] > 20]
            scale = (np.median(ref_v) / max(np.median(src_v), 50.0)) if (len(src_v) > 5 and len(ref_v) > 5) else 1.0
            f0_shift = torch.from_numpy((src["f0_hz"] * float(np.clip(scale, 0.55, 1.85))).astype(np.float32)).unsqueeze(0)
            mel_conv = ae.convert(c, ref_mel, f0n, enn)
            wav_conv = voc(mel_conv, f0_shift).squeeze(0).cpu().numpy()
            sf.write(sample_dir / f"02_unseen_words_in_{ref_name}_voice.wav", wav_conv, SR)

    report = {
        "train_speakers": train_spks,
        "train_items": len(train_items),
        "unseen_items": len(unseen_items),
        "ae_steps": step_ae,
        "ae_final_recon_l1": round(last_recon, 4),
        "ae_final_vq_loss": round(last_vq, 4),
        "ae_adv_speaker_acc": round(last_adv_acc, 4),
        "unseen_recon_l1": round(unseen_err, 4) if unseen_err is not None else None,
        "voc_steps": step_voc,
        "voc_final_stft_loss": round(last_voc, 4),
        "chance_speaker_acc": round(1.0 / max(1, len(train_spks)), 4),
    }
    (out_dir / "pt_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    summary = [
        "=== voicelab_pt Stage-1 Diagnostic Report (v2 anti-metallic) ===",
        f"Training speakers ({len(train_spks)}): {train_spks}",
        f"ContentStyleAE steps: {step_ae} | recon_L1={report.get('ae_final_recon_l1')} | vq_loss={report.get('ae_final_vq_loss')}",
        f"Speaker-leak adversarial acc: {report.get('ae_adv_speaker_acc')} (chance={report.get('chance_speaker_acc')})",
        f"Unseen speaker (speaker4) recon_L1: {report.get('unseen_recon_l1')}",
        f"NeuralVocoderPT steps: {step_voc} | final_MRSTFT_loss={report.get('voc_final_stft_loss')}",
        f"Samples saved to: {sample_dir}/",
    ]
    diag = "\n".join(summary) + "\n"
    (out_dir / "PT_DIAGNOSIS.txt").write_text(diag, encoding="utf-8")
    print("\n" + diag)


if __name__ == "__main__":
    main()
