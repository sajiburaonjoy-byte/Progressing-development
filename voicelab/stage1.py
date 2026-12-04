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


def mel_long(y, chunk=1875):
    """log-mel of a long signal in 30 s pieces (the plain STFT would need gigabytes for an hour of audio)."""
    C = 4 * audio.HOP
    yp = np.pad(y, (C, C), mode="reflect")
    n = len(y) // audio.HOP + 1
    out = []
    for i in range(0, n, chunk):
        j = min(n, i + chunk)
        seg = yp[i * audio.HOP:(j + 3) * audio.HOP + C + 1]
        out.append(audio.log_mel(seg)[4:4 + (j - i)])
    m = np.concatenate(out)[:n]
    if len(m) < n:
        m = np.concatenate([m, np.repeat(m[-1:], n - len(m), 0)])
    return m.astype(np.float32)


def activity(lm):
    lvl = lm.mean(1)
    lo, hi = np.percentile(lvl, 10), np.percentile(lvl, 95)
    act = uniform_filter1d((lvl > lo + 0.25 * (hi - lo)).astype(np.float32), 9) > 0.5
    return act, float(np.median(lvl[act])) if act.any() else float(np.median(lvl))


def file_denoise(path, denoise):
    """a folder holding a file named .asis is used exactly as it is (no stage-1 denoise): background music/effects/room are
    part of the situation the model should learn, and the stationary-noise subtraction would eat them."""
    return 0.0 if os.path.exists(os.path.join(os.path.dirname(os.path.abspath(path)), ".asis")) else denoise


def cleaned(path, denoise):
    y = preprocess.load_any(path)
    if denoise <= 0:
        return y, None
    c, used = preprocess.denoise_long(y, denoise)
    return c, (preprocess.level_stats(y), preprocess.level_stats(c), max(used))


def load_file(path, cache, denoise=1.0):
    st = os.stat(path)
    key = hashlib.md5(f"{path}|{st.st_size}|{denoise}".encode()).hexdigest()
    cp = os.path.join(cache, key + ".npz")
    if os.path.exists(cp):
        z = np.load(cp)
        return z["mel"], z["act"], float(z["off"]), z["q"]
    y, q = cleaned(path, denoise)
    q = np.array([q[0][0], q[0][1], q[1][0], q[1][1], q[2]] if q else [np.nan] * 5)
    lm = mel_long(y)
    act, off = activity(lm)
    os.makedirs(cache, exist_ok=True)
    np.savez(cp + ".tmp.npz", mel=lm, act=act, off=np.float64(off), q=q)
    os.replace(cp + ".tmp.npz", cp)
    return lm, act, off, q


def load_mixed(path, cache, denoise, mfiles, snr_range, efiles=None):
    """log-mel of (cleaned speech + music), same frames as load_file; music is deterministic per file (speech_music.mix)."""
    from . import speech_music as sm
    st = os.stat(path)
    key = hashlib.md5(f"{path}|{st.st_size}|{denoise}|mix|{snr_range}|{sorted(mfiles)}|{sorted(efiles or [])}".encode()).hexdigest()
    cp = os.path.join(cache, key + ".npz")
    if os.path.exists(cp):
        return np.load(cp)["mel"]
    y, _ = cleaned(path, denoise)
    if efiles is not None:
        mixed = sm.situation(y.astype(np.float32), sm.path_seed(path), mfiles, efiles, snr_range)
    else:
        mixed, _ = sm.mix(y.astype(np.float32), sm.path_seed(path), mfiles, snr_range)
    lm = mel_long(mixed)
    os.makedirs(cache, exist_ok=True)
    np.savez(cp + ".tmp.npz", mel=lm); os.replace(cp + ".tmp.npz", cp)
    return lm


class Data:
    def __init__(self, audio_dir, work, denoise=1.0, log=print, music_dirs=None, music_snr=(3.0, 25.0), effect_dirs=None, train_speakers=()):
        self.denoise = denoise; self.quality = {}
        self.mixed = None; mfiles = []
        if music_dirs is not None:
            from . import speech_music as sm
            mfiles = sm.music_files(music_dirs); self.mixed = []
            efiles = sm.music_files(effect_dirs) if effect_dirs is not None else None
        files = list_files(audio_dir)
        if not files:
            raise SystemExit(f"no audio found in {audio_dir}")
        spk_all = sorted({s for s, _ in files})
        sp = os.path.join(work, "state.json")
        st = json.load(open(sp)) if os.path.exists(sp) else {"held": [], "train": []}
        new = [s for s in spk_all if s not in st["held"] and s not in st["train"]]
        keep = set(train_speakers)                          # owner's list: these speakers are ALWAYS trained on, never held out
        for s in new:
            (st["held"] if len(spk_all) >= 4 and _h(s) % 5 == 0 and s not in keep else st["train"]).append(s)
        for s in [x for x in st["held"] if x in keep]:      # also frees a speaker an earlier run had held out
            st["held"].remove(s); st["train"].append(s)
        cand = [s for s in new if s not in keep]
        if len(spk_all) >= 4 and not st["held"] and cand:
            pick = min(cand, key=_h); st["train"].remove(pick); st["held"].append(pick)
        os.makedirs(work, exist_ok=True)
        json.dump(st, open(sp, "w"))
        self.held_spk = [s for s in spk_all if s in st["held"]]
        self.spk = [s for s in spk_all if s in st["train"]]
        self.files, self.mels, self.offs, self.spec_means = [], [], [], []
        win = {"train": [], "seen": [], "unseen": []}
        t0 = time.time()
        self.dn = []
        for fi, (s, p) in enumerate(files):
            dn = file_denoise(p, denoise); self.dn.append(dn)
            lm, act, off, q = load_file(p, os.path.join(work, "cache"), dn)
            self.quality.setdefault(s, []).append(q)
            self.files.append((s, p)); self.mels.append(lm); self.offs.append(off)
            if self.mixed is not None:
                mm = load_mixed(p, os.path.join(work, "cache"), dn, mfiles, music_snr, efiles)
                self.mixed.append(mm[:len(lm)] if len(mm) >= len(lm) else np.concatenate([mm, np.repeat(mm[-1:], len(lm) - len(mm), 0)]))
            # Remove each recording's stable spectral envelope (speaker/timbre fingerprint).
            # Frame-to-frame pitch movement, energy contour and timing remain available.
            active = np.asarray(act, bool)
            spec_mean = np.median(lm[active], axis=0) if active.any() else np.median(lm, axis=0)
            self.spec_means.append(spec_mean.astype(np.float32))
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
        fr = np.concatenate([self.get(fi, a, np.zeros(64, np.float32), np.ones(64, np.float32))
                             for fi, a in self.win["train"][::7]])
        return fr.mean(0), fr.std(0) + 1e-3

    def get(self, fi, a, mean, std, L=T):
        # Per-recording cepstral/spectral mean normalisation: do not let the codebook
        # memorise a speaker's stationary vocal-tract coloration as a reusable style.
        neutral = self.mels[fi][a:a + L] - self.offs[fi] - self.spec_means[fi]
        return (neutral - mean) / std

    def get_mixed(self, fi, a, mean, std, L=T):
        """same window with background music added; the clean recording's offsets are used, so only the music differs."""
        neutral = self.mixed[fi][a:a + L] - self.offs[fi] - self.spec_means[fi]
        return (neutral - mean) / std


def lr_at(step):
    return 1e-3 * min(1.0, (step + 1) / 100)


def train(D, work, K, stride, minutes, steps, t_start, log=print, levels=1, smooth=0.0, unit_stride=1, music_prob=0.0, as_is=False):
    ck = os.path.join(work, "ckpt"); os.makedirs(ck, exist_ok=True)
    path = os.path.join(ck, f"unitae_s{stride}_k{K}" + (f"_l{levels}" if levels > 1 else "") + (f"_m{smooth:g}" if smooth else "") + (f"_u{unit_stride}" if unit_stride > 1 else "") + ".npz")
    m = UnitAE(stride=stride, K=K, levels=levels, smooth=smooth, unit_stride=unit_stride); opt = nn.Adam(m.p); step = 0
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
        xs = []; xin = []; speaker_ids = []
        picked = rng.choice(len(tw), 8, p=D.p)
        use_mix = D.mixed is not None and music_prob > 0
        for s in picked:
            fi, a = tw[s]; a = int(min(a + rng.integers(0, STEP), len(D.mels[fi]) - T)); clean = D.get(fi, a, mean, std); xs.append(clean)
            if use_mix and rng.random() < music_prob:
                xm = D.get_mixed(fi, a, mean, std); xin.append(xm)
                xs[-1] = xm if as_is else clean       # as_is: situation learning (target = the mixture); else the target is the clean speech
            else:
                xin.append(clean)
            speaker_ids.append(D.spk_of[int(fi)])
        x = np.stack(xs)
        loss, l1, idx = m.loss(np.stack(xin), speaker_ids=np.asarray(speaker_ids), speaker_weight=0.2, target=x if use_mix else None); loss.backward()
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
        idxs, q = m.quantize_np(m.encode(x).data)
        out = m.decode(nn.Tensor(q)).data
    return idxs[0], out


def evaluate(m, D, mean, std, out, step, seed=0):
    rng = np.random.default_rng(seed); K = m.cfg["K"]; rep = {"step": step, "K": K, "stride": m.cfg["stride"]}
    uses = np.zeros((len(D.spk_names), K))
    lines = [f"stage-1 report  (step {step}, {K} units, {m.cfg['stride']*16} ms per unit)",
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
                base_units = ids[0] if isinstance(ids, (list, tuple)) else ids
                uses[D.spk_of[fi]] += np.bincount(np.asarray(base_units).reshape(-1), minlength=K)
        rep[g] = dict(error=float(np.mean(err)), no_information_baseline=float(np.mean(base)), windows=int(len(pick)))
        lines.append(f"   {label:46s} {np.mean(err):.3f}   (predicting the average frame: {np.mean(base):.3f})")
    if D.mixed is not None:
        lines.append("situation windows (speech + music/effects as input and target; clean-input error in brackets):" if getattr(D, "as_is", False) else "speech over music (input = speech + music, target = the clean speech; clean-input error in brackets):")
        rep["music"] = {}
        for g, label in (("seen", "held-out audio, voices seen"), ("unseen", "held-out audio, UNSEEN voices")):
            W = D.win[g]
            if len(W) == 0:
                continue
            pick = W[rng.choice(len(W), min(120, len(W)), replace=False)]; em, ec = [], []
            for k in range(0, len(pick), 24):
                xc = np.stack([D.get(fi, a, mean, std) for fi, a in pick[k:k + 24]]); xm = np.stack([D.get_mixed(fi, a, mean, std) for fi, a in pick[k:k + 24]])
                tg = xm if getattr(D, "as_is", False) else xc
                _, rm = quantize(m, xm); _, rc = quantize(m, xc); L = min(rm.shape[1], xc.shape[1])
                em.append(np.abs(rm[:, :L] - tg[:, :L]).mean()); ec.append(np.abs(rc[:, :L] - xc[:, :L]).mean())
            rep["music"][g] = dict(error_with_music=float(np.mean(em)), error_clean_input=float(np.mean(ec)))
            lines.append(f"   {label:46s} {np.mean(em):.3f}   ({np.mean(ec):.3f})")
    lines.append("error per speaker / situation (training + held-out windows; 'as is' = used without denoise, e.g. with music):")
    rep["per_speaker"] = {}
    allw = np.concatenate([D.win["train"], D.win["seen"], D.win["unseen"]])
    for si, sn in enumerate(D.spk_names):
        W = allw[D.spk_of[allw[:, 0]] == si] if len(allw) else allw
        if len(W) == 0:
            continue
        pick = W[rng.choice(len(W), min(48, len(W)), replace=False)]; e = []
        for k in range(0, len(pick), 24):
            x = np.stack([D.get(fi, a, mean, std) for fi, a in pick[k:k + 24]]); _, rec = quantize(m, x); L = min(rec.shape[1], x.shape[1])
            e.append(np.abs(rec[:, :L] - x[:, :L]).mean())
        asis = any(D.dn[i] == 0 and D.files[i][0] == sn and D.denoise > 0 for i in range(len(D.files)))
        rep["per_speaker"][sn] = dict(error=float(np.mean(e)), windows=int(len(W)), as_is=bool(asis), held_out=sn in D.held_spk)
        lines.append(f"   {sn:12s} {np.mean(e):.3f}  ({len(W)} windows){'  as is' if asis else ''}{'  [unseen voice]' if sn in D.held_spk else ''}")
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


def samples(m, D, mean, std, out, n=3, L=250):
    sd = os.path.join(out, "samples"); os.makedirs(sd, exist_ok=True)
    rng = np.random.default_rng(1); done = 0
    for g in ("unseen", "seen"):
        W = D.win[g]
        for s in (rng.permutation(len(W)) if len(W) else []):
            if done >= n:
                return
            fi, a = W[s]
            if a + L > len(D.mels[fi]):
                continue
            x = D.get(fi, a, mean, std, L)[None]
            idx, rec = quantize(m, x)
            raw = preprocess.load_any(D.files[fi][1])[a * audio.HOP:(a + L - 1) * audio.HOP]
            heard = cleaned(D.files[fi][1], D.dn[fi])[0][a * audio.HOP:(a + L - 1) * audio.HOP]
            tag = f"{g}_{D.files[fi][0]}_{done+1}"
            neutral_mel = audio.smooth_log_mel(rec[0] * std + mean, sigma=0.55)
            wav = audio.fgla(audio.mel_to_mag(neutral_mel), None, 200)
            for nm, w in (("1_original", raw), ("2_cleaned_input", heard), ("3_repeated_by_model", wav)):
                z, _ = master.master(w, -18.0, -1.0); audio.wavfile.write(os.path.join(sd, f"{tag}_{nm}.wav"), audio.SR, (z * 32767).astype(np.int16))
            done += 1


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--audio", nargs="+", default=["data/audio"], help="one or more audio folders"); ap.add_argument("--work", default="work"); ap.add_argument("--out", default="out")
    ap.add_argument("--minutes", type=float, default=300); ap.add_argument("--steps", type=int, default=0)
    ap.add_argument("--K", type=int, default=96); ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--levels", type=int, default=1); ap.add_argument("--smooth", type=float, default=0.02); ap.add_argument("--unit-stride", type=int, default=4)
    ap.add_argument("--samples", type=int, default=3); ap.add_argument("--denoise", type=float, default=1.0); ap.add_argument("--no-train", action="store_true")
    ap.add_argument("--music-dir", nargs="*", default=None, help="folders with music clips; with --music-prob > 0 the input carries music, the target stays clean speech")
    ap.add_argument("--situation-prob", type=float, default=0.0, help="learn situations AS THEY ARE: this share of the windows gets music + sound effects added and the model must reproduce the whole mixture (input = target)")
    ap.add_argument("--effect-dir", nargs="*", default=None)
    ap.add_argument("--train-speakers", nargs="*", default=[], help="speaker folders that are always trained on and never held out as the unseen-voice test")
    ap.add_argument("--music-prob", type=float, default=0.0); ap.add_argument("--music-snr", nargs=2, type=float, default=[3.0, 25.0])
    a = ap.parse_args(argv)
    t_start = time.time()
    prob = a.situation_prob if a.situation_prob > 0 else a.music_prob; as_is = a.situation_prob > 0
    D = Data(a.audio, a.work, a.denoise, music_dirs=((a.music_dir if a.music_dir is not None else ["data/handler/music"]) if prob > 0 else None), music_snr=tuple(a.music_snr),
             effect_dirs=((a.effect_dir if a.effect_dir is not None else ["data/handler/effects"]) if as_is else None), train_speakers=a.train_speakers); D.as_is = as_is
    if a.no_train:
        a.minutes = 0
    m, mean, std, step = train(D, a.work, a.K, a.stride, a.minutes, a.steps, t_start, levels=a.levels, smooth=a.smooth, unit_stride=a.unit_stride, music_prob=prob, as_is=as_is)
    evaluate(m, D, mean, std, a.out, step)
    samples(m, D, mean, std, a.out, a.samples)
    if os.path.exists(os.path.join(a.work, "train_log.tsv")):
        import shutil; shutil.copy(os.path.join(a.work, "train_log.tsv"), os.path.join(a.out, "train_log.tsv"))
    print("done; results in", a.out)


if __name__ == "__main__":
    main()
