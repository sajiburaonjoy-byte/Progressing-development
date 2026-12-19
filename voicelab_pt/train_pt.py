"""Stage-1 PyTorch CPU trainer v3: Resumable ContentStyleAE + MPD-lite GAN Vocoder."""
import argparse
import json
import pathlib
import random
import time
import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F

from voicelab_pt.audio_pt import SR, HOP, extract_features
from voicelab_pt.content_ae import ContentStyleAE
from voicelab_pt.vocoder_pt import NeuralVocoderPT, MultiResSTFTLoss
from voicelab_pt.disc_pt import MPDLite, discriminator_loss, generator_loss, feature_matching_loss
from voicelab_pt.checkpoint_pt import SCHEMA_VERSION, save_bundle, load_bundle


def normalize_peak(y: np.ndarray, target_peak: float = 0.85) -> np.ndarray:
    y = np.asarray(y, dtype=np.float32)
    pk = float(np.abs(y).max())
    if pk > 1e-4:
        y = y * (target_peak / pk)
    return np.clip(y, -0.99, 0.99)


def map_pitch_to_reference_scale(src_f0_hz: np.ndarray, ref_f0_hz: np.ndarray):
    """Map source pitch contour strictly inside reference speaker's own median/p10-p90 register."""
    src_f0 = np.asarray(src_f0_hz, dtype=np.float32)
    ref_f0 = np.asarray(ref_f0_hz, dtype=np.float32)
    src_v = src_f0[src_f0 > 20.0]
    ref_v = ref_f0[ref_f0 > 20.0]
    if len(src_v) < 5 or len(ref_v) < 5:
        out_hz = src_f0.copy()
        out_norm = np.zeros_like(out_hz, dtype=np.float32)
        return out_hz, out_norm

    src_st = 12.0 * np.log2(np.maximum(src_v, 20.0))
    ref_st = 12.0 * np.log2(np.maximum(ref_v, 20.0))
    src_med = float(np.median(src_st))
    ref_med = float(np.median(ref_st))
    src_span = max(float(np.percentile(src_st, 90) - np.percentile(src_st, 10)), 1.5)
    ref_span = max(float(np.percentile(ref_st, 90) - np.percentile(ref_st, 10)), 1.5)
    # Keep natural expression without letting source exceed ref scale
    ratio = float(np.clip(ref_span / src_span, 0.5, 1.35))
    lo_lim = float(np.percentile(ref_st, 10)) - 2.0
    hi_lim = float(np.percentile(ref_st, 90)) + 2.0

    out_hz = np.zeros_like(src_f0, dtype=np.float32)
    out_norm = np.zeros_like(src_f0, dtype=np.float32)
    voiced = src_f0 > 20.0
    mapped_st = ref_med + (12.0 * np.log2(np.maximum(src_f0[voiced], 20.0)) - src_med) * ratio
    mapped_st = np.clip(mapped_st, lo_lim, hi_lim)
    out_hz[voiced] = (2.0 ** (mapped_st / 12.0)).astype(np.float32)
    out_norm[voiced] = np.clip((mapped_st - ref_med) / 6.0, -3.0, 3.0).astype(np.float32)
    return out_hz, out_norm


def load_wav_16k(path: pathlib.Path, max_sec: float = 12.0) -> np.ndarray:
    y, sr = sf.read(str(path), dtype="float32", always_2d=False)
    if y.ndim > 1:
        y = y.mean(axis=1)
    if sr != SR:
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
    win = 1024
    f0 = np.zeros(n_frames, dtype=np.float32)
    en = np.zeros(n_frames, dtype=np.float32)
    min_lag, max_lag = SR // 420, SR // 65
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
            if ac[lag] > 0.38:
                f0[i] = SR / float(lag)

    # 5-frame median + 3-frame smoothing removes robotic pitch-jitter buzz
    f0_sm = f0.copy()
    for i in range(len(f0)):
        if f0[i] > 20.0:
            vals = f0[max(0, i - 2):min(len(f0), i + 3)]
            v = vals[vals > 20.0]
            if len(v) >= 2:
                f0_sm[i] = float(np.median(v))
    f0_s2 = f0_sm.copy()
    for i in range(1, len(f0_sm) - 1):
        if f0_sm[i] > 20.0 and f0_sm[i - 1] > 20.0 and f0_sm[i + 1] > 20.0:
            f0_s2[i] = 0.25 * f0_sm[i - 1] + 0.5 * f0_sm[i] + 0.25 * f0_sm[i + 1]
    f0 = f0_s2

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


def collect_clips(dirs, roles_path: pathlib.Path, max_per_spk: int = 90):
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
                    "spk": spk, "path": str(p), "y": y, "raw": raw, "norm": norm,
                    "f0_hz": f0_hz, "f0_norm": f0_norm, "en_norm": en_norm,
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
    ap.add_argument("--work", default="work_pt")
    ap.add_argument("--out", default="out_pt")
    ap.add_argument("--ae-minutes", type=float, default=35.0)
    ap.add_argument("--voc-minutes", type=float, default=0.0)
    ap.add_argument("--codebook", type=int, default=256)
    ap.add_argument("--levels", type=int, default=2)
    ap.add_argument("--fresh", action="store_true")
    args = ap.parse_args()

    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)

    work_dir = pathlib.Path(args.work) / "ckpt"
    out_dir = pathlib.Path(args.out)
    sample_dir = out_dir / "samples"
    work_dir.mkdir(parents=True, exist_ok=True)
    sample_dir.mkdir(parents=True, exist_ok=True)

    train_clips, unseen_clips = collect_clips(
        [pathlib.Path(args.audio), pathlib.Path(args.stream)],
        pathlib.Path(args.roles),
        max_per_spk=90,
    )
    train_items = build_feature_cache(train_clips)
    unseen_items = build_feature_cache(unseen_clips)
    train_spks = sorted({it["spk"] for it in train_items})
    spk_to_id = {s: i for i, s in enumerate(train_spks)}
    print(f"Loaded train={len(train_items)} ({len(train_spks)} spks) | unseen={len(unseen_items)}")
    if not train_items:
        raise SystemExit("No training audio found!")

    # ---------- Phase A: Resumable ContentStyleAE ----------
    ae_cfg = {"n_speakers": max(2, len(train_spks)), "codebook": args.codebook, "levels": args.levels}
    ae = ContentStyleAE(n_speakers=ae_cfg["n_speakers"], codebook_size=ae_cfg["codebook"], n_levels=ae_cfg["levels"])
    opt_ae = torch.optim.AdamW(ae.parameters(), lr=1e-3, weight_decay=1e-4)
    ae_ckpt = work_dir / "content_ae.pt"
    step_ae, ae_meta = (0, {}) if args.fresh else load_bundle(ae_ckpt, model=ae, optimizer=opt_ae, expected_cfg=ae_cfg)
    for pg in opt_ae.param_groups:
        pg["lr"] = 1e-3

    t0 = time.time()
    ae_budget = args.ae_minutes * 60.0
    last_recon, last_vq, last_adv_acc = 0.0, 0.0, 0.0
    while (time.time() - t0) < ae_budget:
        cmvn_b, raw_b, f0n_b, enn_b, spk_b = sample_batch(train_items, spk_to_id, batch_size=8, seg_frames=96)
        grl = min(0.4, step_ae / 600.0 * 0.4)
        pred_mel, _, vq_loss, adv_logits, _ = ae(cmvn_b, raw_b, f0n_b, enn_b, grl_lambda=grl)
        l1_mel = F.l1_loss(pred_mel, raw_b)
        # Preserve sharp formant peaks & transitions so SpeechT5HiFiGAN doesn't buzz
        dt_loss = F.l1_loss(pred_mel[:, 1:, :] - pred_mel[:, :-1, :], raw_b[:, 1:, :] - raw_b[:, :-1, :])
        df_loss = F.l1_loss(pred_mel[:, :, 1:] - pred_mel[:, :, :-1], raw_b[:, :, 1:] - raw_b[:, :, :-1])
        recon_loss = l1_mel + 0.5 * dt_loss + 0.35 * df_loss
        adv_loss = F.cross_entropy(adv_logits, spk_b)
        loss = recon_loss + 0.25 * vq_loss + 0.15 * adv_loss
        opt_ae.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(ae.parameters(), 2.0)
        opt_ae.step()
        step_ae += 1
        last_recon = float(recon_loss.item())
        last_vq = float(vq_loss.item())
        last_adv_acc = float((adv_logits.argmax(dim=-1) == spk_b).float().mean().item())
        if step_ae % 200 == 0:
            print(f"[AE step {step_ae}] recon={last_recon:.4f} vq={last_vq:.4f} spk_acc={last_adv_acc:.2f} elapsed={time.time()-t0:.0f}s")

    ae.eval()
    unseen_err = None
    if unseen_items:
        with torch.no_grad():
            errs = []
            for it in unseen_items[:8]:
                pred, _, _, _, _ = ae(
                    torch.from_numpy(it["norm"]).unsqueeze(0),
                    torch.from_numpy(it["raw"]).unsqueeze(0),
                    torch.from_numpy(it["f0_norm"]).unsqueeze(0),
                    torch.from_numpy(it["en_norm"]).unsqueeze(0),
                    grl_lambda=0.0,
                )
                errs.append(float(F.l1_loss(pred, torch.from_numpy(it["raw"]).unsqueeze(0)).item()))
            unseen_err = float(np.mean(errs))

    save_bundle(ae_ckpt, model=ae, optimizer=opt_ae, step=step_ae, cfg=ae_cfg, meta={"speakers": train_spks, "last_recon": last_recon})

    # ---------- Phase B: Resumable NeuralVocoderPT + MPD-lite GAN ----------
    voc_cfg = {"channels": 256, "n_harmonics": 16}
    disc_cfg = {"periods": [2, 3, 5, 7]}
    voc = NeuralVocoderPT(channels=voc_cfg["channels"])
    disc = MPDLite(periods=tuple(disc_cfg["periods"]))
    stft_loss_fn = MultiResSTFTLoss()
    opt_voc = torch.optim.AdamW(voc.parameters(), lr=8e-4, weight_decay=1e-5)
    opt_disc = torch.optim.AdamW(disc.parameters(), lr=4e-4, weight_decay=1e-5)

    voc_ckpt = work_dir / "vocoder_pt.pt"
    disc_ckpt = work_dir / "disc_pt.pt"
    step_voc, voc_meta = (0, {}) if args.fresh else load_bundle(voc_ckpt, model=voc, optimizer=opt_voc, expected_cfg=voc_cfg)
    if not args.fresh:
        load_bundle(disc_ckpt, model=disc, optimizer=opt_disc, expected_cfg=disc_cfg)

    t1 = time.time()
    voc_budget = args.voc_minutes * 60.0
    last_stft, last_gan, last_d = 0.0, 0.0, 0.0
    while (time.time() - t1) < voc_budget:
        mel_b, f0_b, wav_b = sample_vocoder_batch(train_items, batch_size=4, seg_frames=32)
        pred_wav = voc(mel_b, f0_b)
        L = min(pred_wav.shape[-1], wav_b.shape[-1])
        real_w = wav_b[..., :L].unsqueeze(1)
        fake_w = pred_wav[..., :L].unsqueeze(1)

        # Gentle GAN warmup after step 600 so STFT anchors first
        use_gan = step_voc >= 600
        if use_gan:
            r_outs, f_outs, _, _ = disc(real_w, fake_w.detach())
            d_loss = discriminator_loss(r_outs, f_outs)
            opt_disc.zero_grad()
            d_loss.backward()
            torch.nn.utils.clip_grad_norm_(disc.parameters(), 2.0)
            opt_disc.step()
            last_d = float(d_loss.item())

        stft_l = stft_loss_fn(pred_wav[..., :L], wav_b[..., :L])
        if use_gan:
            _, f_outs_g, r_fmaps, f_fmaps = disc(real_w, fake_w)
            g_adv = generator_loss(f_outs_g)
            fm_l = feature_matching_loss(r_fmaps, f_fmaps)
            g_loss = stft_l + 0.15 * g_adv + 2.0 * fm_l
            last_gan = float(g_adv.item())
        else:
            g_loss = stft_l

        opt_voc.zero_grad()
        g_loss.backward()
        torch.nn.utils.clip_grad_norm_(voc.parameters(), 2.0)
        opt_voc.step()

        step_voc += 1
        last_stft = float(stft_l.item())
        if step_voc % 200 == 0:
            print(f"[VOC step {step_voc}] stft={last_stft:.4f} gan={last_gan:.3f} d={last_d:.3f} elapsed={time.time()-t1:.0f}s")

    prev_best = voc_meta.get("best_stft_loss", 99.0)
    best_stft = min(prev_best, last_stft)
    save_bundle(voc_ckpt, model=voc, optimizer=opt_voc, step=step_voc, cfg=voc_cfg, meta={"best_stft_loss": best_stft})
    save_bundle(disc_ckpt, model=disc, optimizer=opt_disc, step=step_voc, cfg=disc_cfg, meta={})

    # ---------- Phase C: Generate Peak-Normalized Listening Samples ----------
    voc.eval()
    src = unseen_items[0] if unseen_items else train_items[0]
    sf.write(sample_dir / "00_unseen_original.wav", normalize_peak(src["y"]), SR)

    with torch.no_grad():
        c = torch.from_numpy(src["norm"]).unsqueeze(0)
        r = torch.from_numpy(src["raw"]).unsqueeze(0)
        f0_hz = torch.from_numpy(src["f0_hz"]).unsqueeze(0)
        f0n = torch.from_numpy(src["f0_norm"]).unsqueeze(0)
        enn = torch.from_numpy(src["en_norm"]).unsqueeze(0)

        mel_self = ae.convert(c, r, f0n, enn)
        wav_self = voc(mel_self, f0_hz).squeeze(0).cpu().numpy()
        sf.write(sample_dir / "01_unseen_neural_recon.wav", normalize_peak(wav_self), SR)

        for ref_name in ("speaker2", "speaker3"):
            ref_candidates = [it for it in train_items if it["spk"] == ref_name]
            if not ref_candidates:
                continue
            ref_it = ref_candidates[0]
            ref_mel = torch.from_numpy(ref_it["raw"]).unsqueeze(0)
            ref_f0_pool = np.concatenate([it["f0_hz"] for it in ref_candidates[:12]])
            mapped_hz_np, mapped_norm_np = map_pitch_to_reference_scale(src["f0_hz"], ref_f0_pool)
            f0_shift = torch.from_numpy(mapped_hz_np).unsqueeze(0)
            f0_mapped_n = torch.from_numpy(mapped_norm_np).unsqueeze(0)
            mel_conv = ae.convert(c, ref_mel, f0_mapped_n, enn)
            wav_conv = voc(mel_conv, f0_shift).squeeze(0).cpu().numpy()
            sf.write(sample_dir / f"02_unseen_words_in_{ref_name}_voice.wav", normalize_peak(wav_conv), SR)

    # --- A/B Pretrained HiFi-GAN (MIT) comparison ---
    hifigan_ok = False
    try:
        from voicelab_pt.pretrained_vocoder import PretrainedHiFiGAN
        hf_voc = PretrainedHiFiGAN()
        with torch.no_grad():
            c = torch.from_numpy(src["norm"]).unsqueeze(0)
            r = torch.from_numpy(src["raw"]).unsqueeze(0)
            f0n = torch.from_numpy(src["f0_norm"]).unsqueeze(0)
            enn = torch.from_numpy(src["en_norm"]).unsqueeze(0)

            mel_self = ae.convert(c, r, f0n, enn)
            wav_hf_self = hf_voc.render(mel_self).squeeze(0).numpy()
            sf.write(sample_dir / "03_hifigan_recon.wav", normalize_peak(wav_hf_self), SR)

            wav_hf_gt = hf_voc.render(r).squeeze(0).numpy()
            sf.write(sample_dir / "03_hifigan_gt_mel_check.wav", normalize_peak(wav_hf_gt), SR)

            for idx, ref_name in enumerate(("speaker2", "speaker3"), start=4):
                ref_cands = [it for it in train_items if it["spk"] == ref_name]
                if not ref_cands:
                    continue
                ref_mel = torch.from_numpy(ref_cands[0]["raw"]).unsqueeze(0)
                ref_f0_pool = np.concatenate([it["f0_hz"] for it in ref_cands[:12]])
                _, mapped_norm_np = map_pitch_to_reference_scale(src["f0_hz"], ref_f0_pool)
                f0_mapped_n = torch.from_numpy(mapped_norm_np).unsqueeze(0)
                mel_conv = ae.convert(c, ref_mel, f0_mapped_n, enn)
                wav_hf = hf_voc.render(mel_conv).squeeze(0).numpy()
                sf.write(sample_dir / f"0{idx}_hifigan_{ref_name}.wav", normalize_peak(wav_hf), SR)
        hifigan_ok = True
        print("[HiFi-GAN A/B] Rendered MIT SpeechT5HiFiGAN comparison samples!")
    except Exception as exc:
        print(f"[HiFi-GAN A/B] Skipped ({exc})")

    report = {
        "schema_version": SCHEMA_VERSION,
        "fresh_start": bool(args.fresh),
        "train_speakers": train_spks,
        "train_items": len(train_items),
        "unseen_items": len(unseen_items),
        "ae_total_steps": step_ae,
        "ae_final_recon_l1": round(last_recon, 4),
        "ae_final_vq_loss": round(last_vq, 4),
        "ae_adv_speaker_acc": round(last_adv_acc, 4),
        "chance_speaker_acc": round(1.0 / max(1, len(train_spks)), 4),
        "unseen_recon_l1": round(unseen_err, 4) if unseen_err is not None else None,
        "voc_total_steps": step_voc,
        "voc_final_stft_loss": round(last_stft, 4),
        "voc_best_stft_loss": round(best_stft, 4),
        "voc_last_gan_loss": round(last_gan, 4),
        "voc_last_disc_loss": round(last_d, 4),
        "hifigan_ab_ok": hifigan_ok,
    }
    (out_dir / "pt_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    r_l1 = report["ae_final_recon_l1"]
    r_vq = report["ae_final_vq_loss"]
    r_spk = report["ae_adv_speaker_acc"]
    r_ch = report["chance_speaker_acc"]
    r_un = report["unseen_recon_l1"]
    r_st = report["voc_final_stft_loss"]
    r_bst = report["voc_best_stft_loss"]
    r_gl = report["voc_last_gan_loss"]
    r_dl = report["voc_last_disc_loss"]
    summary = [
        "=== voicelab_pt v3 (MPD-lite GAN + Resumable Checkpoint) ===",
        f"Training speakers ({len(train_spks)}): {train_spks}",
        f"ContentStyleAE total steps: {step_ae} | recon_L1={r_l1} | vq_loss={r_vq}",
        f"Speaker-leak acc: {r_spk} (chance={r_ch})",
        f"Unseen speaker (speaker4) recon_L1: {r_un}",
        f"NeuralVocoderPT+MPD total steps: {step_voc} | STFT={r_st} (best={r_bst})",
        f"GAN G_loss={r_gl} | D_loss={r_dl}",
        f"Normalized WAV samples saved to: {sample_dir}/ (peak=0.85)",
    ]
    diag = "\n".join(summary) + "\n"
    (out_dir / "PT_DIAGNOSIS.txt").write_text(diag, encoding="utf-8")
    print("\n" + diag)


if __name__ == "__main__":
    main()
