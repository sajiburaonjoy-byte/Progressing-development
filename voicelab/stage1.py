"""Stage 1 (audio only, no text): learn to hear and to repeat sounds, then test on voices never trained on.

  python -m voicelab.stage1 --audio data/audio --work work --out out --minutes 300

Audio layout: data/audio/<speaker>/*.flac|wav|mp3|m4a|...   (files directly in data/audio belong to speaker "main")
Every run continues exactly where the last one stopped (work/ckpt/*.npz).  --minutes is the wall-clock budget of the
whole process (training stops by itself, then the evaluation and the listening samples are written to --out).

Noise: every file is high-passed and denoised before training with a strength measured per recording (clean recordings are
left almost untouched; --denoise 0 switches it off, --denoise 1 = automatic). The FLAC originals in the repo are never changed.

Held-out data (never trained on):
  * time blocks (1 of 10 blocks of 20 s) of every training speaker -> "seen voice, new audio"
  * whole speakers (needs >= 4 speakers; ~20 % by name hash, decided once and then frozen in work/state.json)
    -> "unseen voice": the real test of the first wish (recognise sounds of voices it never heard in training)
"""
import argparse
import hashlib
import json
import os
import time
import numpy as np
from scipy.ndimage import uniform_filter1d
from . import audio, master, nn, preprocess
from .unitlab import UnitAE

T = 128
STEP = 16
BLOCK = 1250
MEDIA = (".flac", ".wav", ".mp3", ".m4a", ".ogg", ".opus", ".aac", ".mp4", ".mkv", ".webm", ".mov", ".avi")


def _h(s):
    return int(hashlib.md5(s.encode()).hexdigest(), 16)


def list_files(roots):
    """roots = one folder or several; a missing folder is skipped (the streamed shard folder may not exist yet)."""
    out = []
    for root in ([roots] if isinstance(roots, str) else roots):
        for dp, _, fns in os.walk(root):
            for fn in sorted(fns):
                if fn.lower().endswith(MEDIA) and not fn.lower().endswith(".side.flac"):
                    p = os.path.join(dp, fn)
                    rel = os.path.relpath(p, root).split(os.sep)
                    out.append((rel[0] if len(rel) > 1 else "main", p))
    return sorted(out, key=lambda t: t[1])


def mel_long(y, n_mels=64, chunk=1875):
    """log-mel of a long signal in 30 s pieces (the plain STFT would need gigabytes for an hour of audio)."""
    C = 4 * audio.HOP
    yp = np.pad(y, (C, C), mode="reflect")
    n = len(y) // audio.HOP + 1
    out = []
    for i in range(0, n, chunk):
        j = min(n, i + chunk)
        seg = yp[i * audio.HOP:(j + 3) * audio.HOP + C + 1]
        out.append(audio.log_mel(seg, n_mels)[4:4 + (j - i)])
    m = np.concatenate(out)[:n]
    if len(m) < n:
        m = np.concatenate([m, np.repeat(m[-1:], n - len(m), 0)])
    return m.astype(np.float32)


def activity(lm):
    lvl = lm.mean(1)
    lo, hi = np.percentile(lvl, 10), np.percentile(lvl, 95)
    act = uniform_filter1d((lvl > lo + 0.25 * (hi - lo)).astype(np.float32), 9) > 0.5
    return act, float(np.median(lvl[act])) if act.any() else float(np.median(lvl))


def cleaned(path, denoise):
    y = preprocess.load_any(path)
    if denoise <= 0:
        return y, None
    c, used = preprocess.denoise_long(y, denoise)
    return c, (preprocess.level_stats(y), preprocess.level_stats(c), max(used))


def load_file(path, cache, denoise=1.0, n_mels=64):
    st = os.stat(path)
    key = hashlib.md5(f"{path}|{st.st_size}|{denoise}|mel={n_mels}".encode()).hexdigest()
    cp = os.path.join(cache, key + ".npz")
    if os.path.exists(cp):
        z = np.load(cp)
        return z["mel"], z["act"], float(z["off"]), z["q"]
    y, q = cleaned(path, denoise)
    q = np.array([q[0][0], q[0][1], q[1][0], q[1][1], q[2]] if q else [np.nan] * 5)
    lm = mel_long(y, n_mels)
    act, off = activity(lm)
    os.makedirs(cache, exist_ok=True)
    np.savez(cp + ".tmp.npz", mel=lm, act=act, off=np.float64(off), q=q)
    os.replace(cp + ".tmp.npz", cp)
    return lm, act, off, q


class Data:
    def __init__(self, audio_dir, work, denoise=1.0, n_mels=64, log=print):
        self.denoise = denoise; self.n_mels = int(n_mels); self.quality = {}
        files = list_files(audio_dir)
        if not files:
            raise SystemExit(f"no audio found in {audio_dir}")
        spk_all = sorted({s for s, _ in files})
        sp = os.path.join(work, "state.json")
        st = json.load(open(sp)) if os.path.exists(sp) else {"held": [], "train": []}
        new = [s for s in spk_all if s not in st["held"] and s not in st["train"]]
        for s in new:
            (st["held"] if len(spk_all) >= 4 and _h(s) % 5 == 0 else st["train"]).append(s)
        if len(spk_all) >= 4 and not st["held"] and new:
            pick = min(new, key=_h); st["train"].remove(pick); st["held"].append(pick)
        os.makedirs(work, exist_ok=True)
        json.dump(st, open(sp, "w"))
        self.held_spk = [s for s in spk_all if s in st["held"]]
        self.spk = [s for s in spk_all if s in st["train"]]
        self.files, self.mels, self.offs = [], [], []
        win = {"train": [], "seen": [], "unseen": []}
        t0 = time.time()
        for fi, (s, p) in enumerate(files):
            lm, act, off, q = load_file(p, os.path.join(work, "cache"), denoise, self.n_mels)
            self.quality.setdefault(s, []).append(q)
            self.files.append((s, p)); self.mels.append(lm); self.offs.append(off)
            ck = np.concatenate([[0], np.cumsum(act)])
            held_blk = lambda b: _h(f"{p}|{b}") % 10 == 0
            for a in range(0, len(lm) - T, STEP):
                if (ck[a + T] - ck[a]) / T < 0.5:
                    continue
                if s in self.held_spk:
                    win["unseen"].append((fi, a)); continue
                h0, h1 = held_blk(a // BLOCK), held_blk((a + T) // BLOCK)
                if not h0 and not h1:
                    win["train"].append((fi, a))
                elif h0 and h1:
                    win["seen"].append((fi, a))
        self.win = {k: np.array(v, dtype=np.int64).reshape(-1, 2) for k, v in win.items()}
        hrs = sum(len(m) for m in self.mels) * audio.HOP / audio.SR / 3600
        log(f"audio: {len(files)} files, {hrs:.2f} h, speakers {len(spk_all)} (held-out speakers: {self.held_spk or 'none'}); "
            f"windows train {len(self.win['train'])}, held seen-voice {len(self.win['seen'])}, held unseen-voice {len(self.win['unseen'])} "
            f"[prep {time.time()-t0:.0f}s]")
        if len(self.win["train"]) == 0:
            raise SystemExit("not enough speech-like audio to train on")
        self.spk_of = np.array([spk_all.index(s) for s, _ in self.files])
        self.spk_names = spk_all
        cnt = np.bincount(self.spk_of[self.win["train"][:, 0]], minlength=len(spk_all)).astype(float)
        w = 1.0 / np.maximum(cnt[self.spk_of[self.win["train"][:, 0]]], 1)
        self.p = w / w.sum()

    def stats(self):
        fr = np.concatenate([(self.mels[fi][a:a + T] - self.offs[fi]) for fi, a in self.win["train"][::7]])
        return fr.mean(0), fr.std(0) + 1e-3

    def get(self, fi, a, mean, std, L=T):
        return ((self.mels[fi][a:a + L] - self.offs[fi]) - mean) / std


def lr_at(step):
    return 1e-3 * min(1.0, (step + 1) / 100)


def train(D, work, K, stride, n_mels, minutes, steps, t_start, log=print):
    ck = os.path.join(work, "ckpt"); os.makedirs(ck, exist_ok=True)
    suffix = "" if n_mels == 64 else f"_m{n_mels}"
    path = os.path.join(ck, f"unitae_s{stride}_k{K}{suffix}.npz")
    m = UnitAE(n_mels=n_mels, stride=stride, K=K); opt = nn.Adam(m.p); step = 0
    if os.path.exists(path):
        meta = m.load(path, opt); step = meta["step"]
        mean, std = np.array(meta["mean"], np.float32), np.array(meta["std"], np.float32)
        log(f"resumed at step {step}")
    else:
        mean, std = D.stats()
    extra = dict(mean=mean.tolist(), std=std.tolist(), speakers=D.spk, held_speakers=D.held_spk)
    rng = np.random.default_rng(step + 17); tw = D.win["train"]
    count = np.zeros(K); end = step + steps if steps else 10 ** 12
    t0 = time.time(); log_f = open(os.path.join(work, "train_log.tsv"), "a")
    if step == 0:
        log_f.write("step\trecon_l1\tseconds\n")
    while step < end and (time.time() - t_start) / 60 < minutes:
        xs = []
        for s in rng.choice(len(tw), 8, p=D.p):
            fi, a = tw[s]; a = int(min(a + rng.integers(0, STEP), len(D.mels[fi]) - T)); xs.append(D.get(fi, a, mean, std))
        x = np.stack(xs)
        loss, l1, idx = m.loss(x); loss.backward()
        opt.step(lr_at(step), clip=1.0); step += 1
        count += np.bincount(idx.ravel(), minlength=K)
        if step % 100 == 0 and step <= 5000:
            z = m.encode(x).data.reshape(-1, m.cfg["dz"]); dead = m.revive_dead(count, z, rng); count[:] = 0
            if dead and step % 500 == 0:
                log(f"   revived {dead} unused codes")
        if step % 250 == 0:
            log(f"step {step}  recon L1 {l1:.3f}  ({time.time()-t0:.0f}s)")
            log_f.write(f"{step}\t{l1:.4f}\t{time.time()-t0:.0f}\n"); log_f.flush(); m.save(path, opt, step, extra)
    m.save(path, opt, step, extra); log_f.close()
    log(f"trained to step {step}")
    return m, mean, std, step


def quantize(m, x):
    with nn.no_grad():
        z = m.encode(x).data
        E = m.p["E"].data
        B, Tn, d = z.shape
        zf = z.reshape(-1, d)
        idx = ((zf ** 2).sum(1, keepdims=True) - 2 * zf @ E.T + (E ** 2).sum(1)[None]).argmin(1)
        out = m.decode(nn.Tensor(E[idx].reshape(B, Tn, d))).data
    return idx.reshape(B, Tn), out


def evaluate(m, D, mean, std, out, step, seed=0):
    rng = np.random.default_rng(seed); K = m.cfg["K"]; rep = {"step": step, "K": K, "stride": m.cfg["stride"], "n_mels": m.cfg["n_mels"]}
    uses = np.zeros((len(D.spk_names), K))
    lines = [f"stage-1 report  (step {step}, {K} units, {m.cfg['stride']*16} ms per unit, {m.cfg['n_mels']} mel bins)",
             "error = mean |difference| of normalised log-mel, lower is better"]
    for g, label in (("train", "training audio"), ("seen", "held-out audio, voices seen in training"), ("unseen", "held-out audio, UNSEEN voices")):
        W = D.win[g]
        if len(W) == 0:
            lines.append(f"   {label:46s} (none)"); continue
        pick = W[rng.choice(len(W), min(120, len(W)), replace=False)]
        err, base = [], []
        for k in range(0, len(pick), 24):
            x = np.stack([D.get(fi, a, mean, std) for fi, a in pick[k:k + 24]])
            idx, rec = quantize(m, x)
            L = min(rec.shape[1], x.shape[1]); err.append(np.abs(rec[:, :L] - x[:, :L]).mean()); base.append(np.abs(x).mean())
            for (fi, _), ids in zip(pick[k:k + 24], idx):
                uses[D.spk_of[fi]] += np.bincount(ids, minlength=K)
        rep[g] = dict(error=float(np.mean(err)), no_information_baseline=float(np.mean(base)), windows=int(len(pick)))
        lines.append(f"   {label:46s} {np.mean(err):.3f}   (predicting the average frame: {np.mean(base):.3f})")
    tot = uses.sum(0); p = tot / max(tot.sum(), 1); nz = p > 0
    perp = float(np.exp(-(p[nz] * np.log(p[nz])).sum())); rep["units_used"] = int(nz.sum()); rep["perplexity"] = perp
    lines.append(f"units used {int(nz.sum())} of {K}, effective number {perp:.0f}")
    live = uses.sum(1) > 0
    if live.sum() >= 2:
        j = uses[live] / uses.sum(); ps = j.sum(1, keepdims=True); pu = j.sum(0, keepdims=True)
        with np.errstate(divide="ignore", invalid="ignore"):
            mi = float(np.nansum(j * np.log(j / (ps * pu))))
        hs = float(-(ps * np.log(ps)).sum()); rep["speaker_leak"] = mi / hs
        lines.append(f"speaker leak in units: {100*mi/hs:.1f} %  (0 % = units carry only the sound, 100 % = units mostly identify the speaker)")
    if D.denoise > 0:
        lines.append("noise per speaker (SNR = speech level - noise floor; denoise strength is chosen per recording, 0 = left alone):")
        rep["noise"] = {}
        for sp, qs in sorted(D.quality.items()):
            q = np.nanmean(np.array(qs), 0)
            rep["noise"][sp] = dict(snr_before=float(q[1] - q[0]), snr_after=float(q[3] - q[2]), strength=float(q[4]))
            lines.append(f"   {sp:14s} SNR {q[1]-q[0]:.1f} -> {q[3]-q[2]:.1f} dB, speech level change {q[3]-q[1]:+.1f} dB, strength {q[4]:.2f}")
    os.makedirs(out, exist_ok=True)
    json.dump(rep, open(os.path.join(out, "report.json"), "w"), indent=1)
    open(os.path.join(out, "report.txt"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))
    return rep


def samples(m, D, mean, std, out, n=3, max_seconds=10.0):
    sd = os.path.join(out, "samples"); os.makedirs(sd, exist_ok=True)
    rng = np.random.default_rng(1); done = 0; metrics = []
    for g in ("unseen", "seen"):
        W = D.win[g]
        for s in (rng.permutation(len(W)) if len(W) else []):
            if done >= n:
                break
            fi, a = W[s]
            L = min(int(max_seconds * audio.SR / audio.HOP), len(D.mels[fi]) - a - 1)
            if L < 250:
                continue
            x = D.get(fi, a, mean, std, L)[None]
            idx, rec = quantize(m, x)
            start_sample, end_sample = a * audio.HOP, (a + L - 1) * audio.HOP
            raw = preprocess.load_any(D.files[fi][1])[start_sample:end_sample]
            heard = cleaned(D.files[fi][1], D.denoise)[0][start_sample:end_sample]
            tag = f"{g}_{D.files[fi][0]}_{done+1}"
            target_mel = D.mels[fi][a:a + L]
            predicted_mel = rec[0] * std + mean + D.offs[fi]
            input_vocoder = audio.fgla(audio.mel_to_mag(target_mel), None, 100)
            wav = audio.fgla(audio.mel_to_mag(predicted_mel), None, 100)
            for nm, w in (("1_original", raw), ("2_cleaned_input", heard),
                          ("3_cleaned_input_vocoder_reference", input_vocoder),
                          ("4_repeated_by_model", wav)):
                z, _ = master.master(w, -18.0, -1.0)
                audio.wavfile.write(os.path.join(sd, f"{tag}_{nm}.wav"), audio.SR, (z * 32767).astype(np.int16))

            # Compare both rendered outputs against the same cleaned-input target.
            # The reference score estimates vocoder distortion; the model score includes
            # both vocoder distortion and acoustic-model reconstruction error.
            ref_mel = audio.log_mel(input_vocoder, D.n_mels)
            out_mel = audio.log_mel(wav, D.n_mels)
            nr = min(len(target_mel), len(ref_mel))
            no = min(len(target_mel), len(out_mel))
            na = min(rec.shape[1], x.shape[1])
            metrics.append({
                "sample": tag,
                "group": g,
                "source_group": str(D.files[fi][0]),
                "duration_seconds": round((L - 1) * audio.HOP / audio.SR, 3),
                "acoustic_model_l1_normalized_logmel": float(np.abs(rec[0, :na] - x[0, :na]).mean()),
                "vocoder_reference_l1_logmel": float(np.abs(ref_mel[:nr] - target_mel[:nr]).mean()),
                "model_output_l1_logmel": float(np.abs(out_mel[:no] - target_mel[:no]).mean()),
                "model_added_error_over_vocoder": float(np.abs(out_mel[:no] - target_mel[:no]).mean() - np.abs(ref_mel[:nr] - target_mel[:nr]).mean())
            })
            done += 1
    result = {
        "metric_note": "Lower is better. Vocoder reference measures rendering error alone; model output includes acoustic reconstruction plus vocoder error. These are diagnostic comparisons, not perceptual MOS scores.",
        "samples": metrics,
        "summary": {}
    }
    for group in ("unseen", "seen"):
        rows = [r for r in metrics if r["group"] == group]
        if rows:
            result["summary"][group] = {
                key: float(np.mean([r[key] for r in rows]))
                for key in ("acoustic_model_l1_normalized_logmel", "vocoder_reference_l1_logmel",
                            "model_output_l1_logmel", "model_added_error_over_vocoder")
            }
    with open(os.path.join(out, "sample_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    return result


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--audio", nargs="+", default=["data/audio"], help="one or more audio folders"); ap.add_argument("--work", default="work"); ap.add_argument("--out", default="out")
    ap.add_argument("--minutes", type=float, default=300); ap.add_argument("--steps", type=int, default=0)
    ap.add_argument("--K", type=int, default=96); ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--n-mels", type=int, choices=(64, 128, 256), default=64, help="acoustic representation resolution; each resolution has a separate checkpoint")
    ap.add_argument("--samples", type=int, default=3); ap.add_argument("--denoise", type=float, default=1.0); ap.add_argument("--no-train", action="store_true")
    a = ap.parse_args(argv)
    t_start = time.time()
    D = Data(a.audio, a.work, a.denoise, a.n_mels)
    data_ready = time.time()
    if a.no_train:
        a.minutes = 0
    m, mean, std, step = train(D, a.work, a.K, a.stride, a.n_mels, a.minutes, a.steps, t_start)
    train_done = time.time()
    os.makedirs(a.out, exist_ok=True)
    evaluate(m, D, mean, std, a.out, step)
    sample_report = samples(m, D, mean, std, a.out, a.samples)
    if sample_report["samples"]:
        with open(os.path.join(a.out, "report.txt"), "a", encoding="utf-8") as f:
            f.write("\\nSample-level waveform diagnostics (lower is better; not perceptual MOS):\\n")
            for group, vals in sample_report["summary"].items():
                f.write(f"   {group}: vocoder reference {vals['vocoder_reference_l1_logmel']:.3f}; "
                        f"model output {vals['model_output_l1_logmel']:.3f}; "
                        f"additional model error {vals['model_added_error_over_vocoder']:+.3f}\\n")
    evaluation_done = time.time()
    timing = {
        "requested_wall_budget_minutes": float(a.minutes),
        "dataset_preparation_seconds": round(data_ready - t_start, 3),
        "optimization_and_checkpoint_seconds": round(train_done - data_ready, 3),
        "evaluation_and_sample_seconds": round(evaluation_done - train_done, 3),
        "total_stage1_process_seconds": round(evaluation_done - t_start, 3),
        "total_stage1_process_mm_ss": f"{int((evaluation_done-t_start)//60):02d}:{int((evaluation_done-t_start)%60):02d}",
        "training_steps": int(step),
        "n_mels": int(a.n_mels),
        "training_windows": int(len(D.win["train"])),
        "seen_validation_windows": int(len(D.win["seen"])),
        "unseen_validation_windows": int(len(D.win["unseen"])),
    }
    with open(os.path.join(a.out, "run_timing.json"), "w", encoding="utf-8") as f:
        json.dump(timing, f, indent=2)
    if os.path.exists(os.path.join(a.work, "train_log.tsv")):
        import shutil; shutil.copy(os.path.join(a.work, "train_log.tsv"), os.path.join(a.out, "train_log.tsv"))
    print("done; results in", a.out)


if __name__ == "__main__":
    main()
