"""Stage 1: audio-only sound learning and pre-text sound generation.

Voice-only folders are read from data/audio/<speaker>/. Folders containing `.situation`
are excluded. Explicit --train-speakers and --held-out-speakers keep the unseen voice
out of training. No transcripts, text, music mixtures, or automatic denoising are used
by the current voice-only workflow. An optional --reference-voice WAV supplies the
output vocal profile and register for style-transfer and autonomous sound samples. Waveforms are
rendered by the phase-locked harmonic+noise vocoder (no Griffin-Lim).
"""
import argparse
import hashlib
import json
import os
import time
import numpy as np
from scipy.ndimage import gaussian_filter1d, uniform_filter1d
from . import audio, master, nn, preprocess, vocoder, refvoice, musicguard
from .unitlab import UnitAE
from . import sound_prior, unit_memory, unit_analysis, prosody_memory, generation
from . import roles as roles_mod
from . import prosody_net, pause_net, evalmetrics, provenance

T = 128
STEP = 16
BLOCK = 1250
MEDIA = (".flac", ".wav", ".mp3", ".m4a", ".ogg", ".opus", ".aac", ".mp4", ".mkv", ".webm", ".mov", ".avi")


def _h(s):
    return int(hashlib.md5(s.encode()).hexdigest(), 16)


def list_files(roots, exclude_situations=True, excluded=()):
    """Find voice recordings. Folders marked .situation are deliberately excluded from voice-only learning."""
    out = []
    for root in ([roots] if isinstance(roots, str) else roots):
        for dp, _, fns in os.walk(root):
            if exclude_situations and ".situation" in fns:
                continue
            if exclude_situations:
                rel_dir = os.path.relpath(dp, root)
                parts = [] if rel_dir == "." else rel_dir.split(os.sep)
                if any(os.path.exists(os.path.join(root, *parts[:i], ".situation")) for i in range(1, len(parts))):
                    continue
            for fn in sorted(fns):
                if fn.lower().endswith(MEDIA) and not fn.lower().endswith(".side.flac"):
                    p = os.path.join(dp, fn)
                    rel = os.path.relpath(p, root).split(os.sep)
                    if rel[0] in excluded:
                        continue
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
    """Respect .asis source folders; current voice-only workflow passes denoise=0 and leaves originals untouched."""
    return 0.0 if os.path.exists(os.path.join(os.path.dirname(os.path.abspath(path)), ".asis")) else denoise


def cleaned(path, denoise):
    y = preprocess.load_any(path)
    if denoise <= 0:
        return y, None
    c, used = preprocess.denoise_long(y, denoise)
    return c, (preprocess.level_stats(y), preprocess.level_stats(c), max(used))


def load_music_mask(path, cache, n_frames):
    """Frames of a recording that are music-like (sustained partials for >= 1.5 s); cached per file and generation."""
    st = os.stat(path)
    key = hashlib.md5(f"{generation.GENERATION}|musicmask-v1|{path}|{st.st_size}".encode()).hexdigest()
    os.makedirs(cache, exist_ok=True)
    f = os.path.join(cache, f"music_{key}.npy")
    if os.path.exists(f):
        mask = np.load(f)
    else:
        mask = musicguard.music_frame_mask(preprocess.load_any(path))
        np.save(f, mask)
    if len(mask) < n_frames:
        mask = np.pad(mask, (0, n_frames - len(mask)))
    return mask[:n_frames]


def load_file(path, cache, denoise=1.0):
    st = os.stat(path)
    key = hashlib.md5(f"{generation.GENERATION}|pcm-normalize-v2|{path}|{st.st_size}|{denoise}".encode()).hexdigest()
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
    key = hashlib.md5(f"{generation.GENERATION}|{path}|{st.st_size}|{denoise}|mix|{snr_range}|{sorted(mfiles)}|{sorted(efiles or [])}".encode()).hexdigest()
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
    def __init__(self, audio_dir, work, denoise=1.0, log=print, music_dirs=None, music_snr=(3.0, 25.0), effect_dirs=None, train_speakers=(), held_out_speakers=(), excluded=()):
        self.denoise = denoise; self.quality = {}
        self.mixed = None; mfiles = []
        if music_dirs is not None:
            from . import speech_music as sm
            mfiles = sm.music_files(music_dirs); self.mixed = []
            efiles = sm.music_files(effect_dirs) if effect_dirs is not None else None
        files = list_files(audio_dir, exclude_situations=True, excluded=set(excluded))
        self.excluded = sorted(excluded)
        if not files:
            raise SystemExit(f"no voice-only audio found in {audio_dir}; .situation folders are excluded")
        available = sorted({s for s, _ in files})
        requested_train, requested_held = set(train_speakers), set(held_out_speakers)
        if requested_train & requested_held:
            raise SystemExit(f"speaker split overlaps: {sorted(requested_train & requested_held)}")
        if requested_train or requested_held:
            requested = requested_train | requested_held
            missing = sorted(requested - set(available))
            if missing:
                raise SystemExit(f"requested speaker folders have no eligible voice audio: {missing}; available: {available}")
            if not requested_train or not requested_held:
                raise SystemExit("explicit split requires at least one --train-speakers and one --held-out-speakers")
            files = [item for item in files if item[0] in requested]
            spk_all = sorted(requested)
            st = {"held": sorted(requested_held), "train": sorted(requested_train)}
        else:
            spk_all = available
            sp = os.path.join(work, "state.json")
            st = json.load(open(sp)) if os.path.exists(sp) else {"held": [], "train": []}
            new = [s for s in spk_all if s not in st["held"] and s not in st["train"]]
            for s in new:
                (st["held"] if len(spk_all) >= 4 and _h(s) % 5 == 0 else st["train"]).append(s)
            cand = [s for s in new if s not in st["held"]]
            if len(spk_all) >= 4 and not st["held"] and cand:
                pick = min(cand, key=_h); st["train"].remove(pick); st["held"].append(pick)
        os.makedirs(work, exist_ok=True)
        sp = os.path.join(work, "state.json")
        json.dump(st, open(sp, "w"))
        manifest_rows = []
        roots = [os.path.abspath(x) for x in (audio_dir if isinstance(audio_dir, (list, tuple)) else [audio_dir])]
        self.audio_root = roots
        for speaker, path in sorted(files, key=lambda item: (item[0], item[1])):
            absolute = os.path.abspath(path)
            root = next((r for r in roots if os.path.commonpath([absolute, r]) == r), os.path.dirname(absolute))
            relative_path = os.path.relpath(absolute, root)
            digest = hashlib.sha256()
            with open(path, "rb") as source:
                for chunk in iter(lambda: source.read(1024 * 1024), b""):
                    digest.update(chunk)
            manifest_rows.append((speaker, relative_path, os.path.getsize(path), digest.hexdigest()))
        manifest_blob = json.dumps({"split_algorithm": "relative_path_hash_v2", "files": manifest_rows}, separators=(",", ":")).encode()
        self.data_manifest_hash = hashlib.sha256(manifest_blob).hexdigest()
        self.held_spk = [s for s in spk_all if s in st["held"]]
        self.spk = [s for s in spk_all if s in st["train"]]
        self.files, self.mels, self.offs, self.spec_means = [], [], [], []
        self.music = []
        self.music_frames = {}
        win = {"train": [], "seen": [], "unseen": []}
        t0 = time.time()
        self.dn = []
        for (s, p) in files:
            dn = file_denoise(p, denoise)
            try:
                lm, act, off, q = load_file(p, os.path.join(work, "cache"), dn)
            except ValueError as error:
                log(f"skipping unreadable or empty audio {p}: {error}")
                continue
            if len(lm) <= T:
                log(f"skipping audio shorter than one window: {p}")
                continue
            self.dn.append(dn)
            fi = len(self.files)
            self.quality.setdefault(s, []).append(q)
            self.files.append((s, p)); self.mels.append(lm); self.offs.append(off)
            mmask = load_music_mask(p, os.path.join(work, "cache"), len(lm))
            self.music.append(mmask)
            tot = self.music_frames.setdefault(s, [0, 0]); tot[0] += int(mmask.sum()); tot[1] += len(mmask)
            mck = np.concatenate([[0], np.cumsum(mmask)])
            if self.mixed is not None:
                mm = load_mixed(p, os.path.join(work, "cache"), dn, mfiles, music_snr, efiles)
                self.mixed.append(mm[:len(lm)] if len(mm) >= len(lm) else np.concatenate([mm, np.repeat(mm[-1:], len(lm) - len(mm), 0)]))
            # Remove each recording's stable spectral envelope (speaker/timbre fingerprint).
            # Frame-to-frame pitch movement, energy contour and timing remain available.
            active = np.asarray(act, bool)
            spec_mean = np.median(lm[active], axis=0) if active.any() else np.median(lm, axis=0)
            self.spec_means.append(spec_mean.astype(np.float32))
            ck = np.concatenate([[0], np.cumsum(act)])
            relpath = os.path.relpath(p, audio_dir[0] if isinstance(audio_dir, (list, tuple)) else audio_dir)
            held_blk = lambda b: _h(f"{relpath}|{b}") % 10 == 0
            for a in range(0, len(lm) - T, STEP):
                if (ck[a + T] - ck[a]) / T < 0.5:
                    continue
                if (mck[a + T] - mck[a]) / T > 0.10:
                    continue
                if s in self.held_spk:
                    win["unseen"].append((fi, a)); continue
                h0, h1 = held_blk(a // BLOCK), held_blk((a + T) // BLOCK)
                if not h0 and not h1:
                    win["train"].append((fi, a))
                elif h0 and h1:
                    win["seen"].append((fi, a))
        self.win = {k: np.array(v, dtype=np.int64).reshape(-1, 2) for k, v in win.items()}
        for sp_name, (mf, tf) in sorted(self.music_frames.items()):
            log(f"music guard: {sp_name}: {100 * mf / max(tf, 1):.1f}% of the frames are music-like and are never used as speech windows")
        hrs = sum(len(m) for m in self.mels) * audio.HOP / audio.SR / 3600
        log(f"audio: {len(files)} files, {hrs:.2f} h, speakers {len(spk_all)} (held-out speakers: {self.held_spk or 'none'}); "
            f"windows train {len(self.win['train'])}, held seen-voice {len(self.win['seen'])}, held unseen-voice {len(self.win['unseen'])} "
            f"[prep {time.time()-t0:.0f}s]")
        if len(self.win["train"]) == 0:
            raise SystemExit("not enough speech-like audio to train on")
        self.spk_of = np.array([spk_all.index(s) for s, _ in self.files])
        self.spk_names = spk_all
        train_file_ids = self.win["train"][:, 0]
        train_speaker_ids = self.spk_of[train_file_ids]
        per_speaker = np.bincount(train_speaker_ids, minlength=len(spk_all)).astype(np.float64)
        active_train_ids = np.flatnonzero(per_speaker > 0)
        missing_train = [name for name in requested_train if per_speaker[spk_all.index(name)] == 0]
        if missing_train:
            raise SystemExit(f"training speakers have no eligible training windows: {missing_train}")
        if requested_held:
            held_ids = set(np.flatnonzero(np.isin(spk_all, list(requested_held))).tolist())
            missing_held = [spk_all[i] for i in held_ids if not np.any(self.spk_of[self.win["unseen"][:, 0]] == i)]
            if missing_held:
                raise SystemExit(f"held-out speakers have no eligible unseen-validation windows: {missing_held}")
        # Equalise total sampling probability per speaker, then distribute it
        # evenly across that speaker's eligible windows. This prevents a speaker
        # with more source files from dominating the acoustic codebook.
        active = per_speaker[train_speaker_ids] > 0
        w = 1.0 / np.maximum(per_speaker[train_speaker_ids], 1.0)
        w /= max(1, len(active_train_ids))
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
    # New voice-only objective: never resume the previous mixed-situation checkpoint.
    path = os.path.join(ck, f"unitae_{generation.GENERATION}_s{stride}_k{K}" + (f"_l{levels}" if levels > 1 else "") + (f"_m{smooth:g}" if smooth else "") + (f"_u{unit_stride}" if unit_stride > 1 else "") + ".npz")
    m = UnitAE(stride=stride, K=K, levels=levels, smooth=smooth, unit_stride=unit_stride); opt = nn.Adam(m.p); step = 0
    if os.path.exists(path):
        meta = m.load(path, opt)
        if meta.get("speakers") != D.spk or meta.get("held_speakers") != D.held_spk:
            raise ValueError("voice-only checkpoint speaker split differs from this run; use a fresh work/ckpt directory")
        if meta.get("data_manifest_hash") != D.data_manifest_hash:
            raise ValueError("voice-only checkpoint audio manifest differs from this run; audio changed or checkpoint predates manifest tracking; use a fresh work/ckpt directory")
        step = meta["step"]
        mean, std = np.array(meta["mean"], np.float32), np.array(meta["std"], np.float32)
        log(f"resumed voice-only training at step {step}")
    else:
        mean, std = D.stats()
    extra = dict(mean=mean.tolist(), std=std.tolist(), speakers=D.spk, held_speakers=D.held_spk,
                 data_manifest_hash=D.data_manifest_hash)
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
    lines.append("error per speaker (training and held-out audio windows):")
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


def reference_voice_profile(path):
    """Return the reference voice's stable spectral envelope and waveform for carrier-based synthesis."""
    y = preprocess.load_any(path).astype(np.float64)
    if len(y) < audio.SR:
        raise ValueError("reference voice must contain at least one second of audio")
    lm = mel_long(y)
    act, off = activity(lm)
    active = lm[act] if act.any() else lm
    envelope = np.median(active, axis=0).astype(np.float32) + np.float32(off)
    return y, envelope


def _best_voiced_window(y, seconds):
    """Start sample of the most continuously voiced, music-free stretch of y that is `seconds` long."""
    n = int(seconds * audio.SR)
    if len(y) <= n:
        return 0
    f0, _ = vocoder.frame_prosody(y)
    music = musicguard.music_frame_mask(y, len(f0))
    width = max(1, int(round(seconds / vocoder.FRAME_STEP)))
    best, best_i = -1e9, 0
    for i in range(0, max(1, len(f0) - width), 6):
        score = float(np.mean(f0[i:i + width] > 0)) - 3.0 * float(np.mean(music[i:i + width]))
        if score > best:
            best, best_i = score, i
    return min(int(best_i * audio.HOP), len(y) - n)


def _render(mel, f0, voicing, passes=2):
    return vocoder.render(mel, f0, voicing, passes=passes)


def _label(path):
    return os.path.splitext(os.path.basename(path))[0].replace(" ", "_")


def write_roles(D, out, reference_voices, excluded):
    """Say plainly which audio plays which role. Music/situation folders are never speakers."""
    train = ", ".join(D.spk) or "-"
    unseen = ", ".join(D.held_spk) or "-"
    refs = ", ".join(reference_voices) or "none given"
    lines = ["EXPERIMENT ROLES (written by stage1)",
             "",
             f"TRAINING speakers (clean speech only, no music): {train}",
             f"UNSEEN speaker (never trained on, only tested; its tone/style is what gets applied): {unseen}",
             f"REFERENCE voice(s) (their real recorded sounds are the output voice): {refs}",
             f"NOT SPEAKERS, excluded completely (folders marked .situation = speech mixed with music/effects): {', '.join(excluded) or 'none'}",
             "",
             "Every audio file in samples/ is named <window>_<role>_<what>; see samples/READ_ME.txt."]
    os.makedirs(out, exist_ok=True)
    text = "\n".join(lines)
    open(os.path.join(out, "EXPERIMENT_ROLES.txt"), "w").write(text + "\n")
    print(text)


SAMPLE_GUIDE = """HOW TO READ THE FILE NAMES
Every file starts with the unseen speaker's window it belongs to: unseenW1, unseenW2, ...

  *_00_unseen_original              the unseen speaker's real audio. Its tone, style and melody are what the model has to apply.
  *_R-<name>_10_reference_original  the reference voice's real recording (only the sounds the output is made from).
  *_R-<name>_11_reference_sounds_with_unseen_tone
        V6 method: the SOUNDS (words/phonemes) are the reference voice's own recorded speech; the unseen speaker contributes
        only its pitch melody (semitones from its own Sa, 30 % register gravity) and nothing of its voice.
  *_R-<name>_12_unseen_words_in_reference_voice
        The unseen speaker's own words/sounds (as heard by the trained model) spoken with the reference voice's real recorded
        samples, with the unseen speaker's melody.
  *_R-<name>_14_same_as_12_without_vocal_tract_warp
        Same as 12 but the unseen speaker's sounds are NOT adjusted to the reference voice's vocal-tract size. Listen to 12 and 14
        to hear what the adjustment (male -> female formant shift, from the two median pitches) does; sample_quality.json has the factor used.
  *_R-<name>_15_pauses_placed_by_model
        Same words and the real melody as 12, but the unseen speaker's own pauses are removed and the PAUSE MODEL puts
        its pauses back (where it thinks the speaker would break, and for how long). Compare with 12 to hear the pause model;
        pause_net_report.json says how well its breaks match the real ones.
  *_R-<name>_13_unseen_words_tone_predicted_by_model
        Same as 12, but the melody is the one the TRAINED MODEL predicts from the sounds alone (tonic-relative unit pitch
        learned on the training speakers). tone_report.json says how close that is to the real melody.
Nothing else is in this folder unless --extra-samples was used (then files named extra_* appear: model repeating the sound in the
source speaker's own voice, and sequences the model invented without any input)."""


def samples(m, D, mean, std, out, n=3, L=250, reference_voice=None, prior=None, memory=None, prosody=None, extra=False, pnet=None, pausenet=None):
    """Listening samples for the experiment: the unseen speaker's tone/style applied through reference voice(s).

    No Griffin-Lim, no music/situation audio. Output voice = the reference voice's REAL recorded samples (refvoice.py)."""
    sd = os.path.join(out, "samples"); os.makedirs(sd, exist_ok=True)
    rng = np.random.default_rng(1); done = 0
    ref_paths = [reference_voice] if isinstance(reference_voice, str) else list(reference_voice or [])
    refs = []
    for p in ref_paths:
        ry, renv = reference_voice_profile(p)
        rv = refvoice.ReferenceVoice(ry, mean, std, envelope=renv)
        if rv.coverage_warning():
            print("WARNING:", _label(p), rv.coverage_warning())
        refs.append((_label(p), rv, ry))
    write_roles(D, out, [_label(p) for p in ref_paths], sorted(excluded_folders(D)))
    tonics = np.asarray(prosody["tonics"], np.float64) if prosody is not None else np.zeros(0)
    tonics = tonics[tonics > 0]
    neutral_base = float(np.median(tonics)) if len(tonics) else 130.0
    unit_duration = int(m.cfg["stride"] * m.cfg.get("unit_stride", 1))
    tone_rows = []
    quality = {}

    pros_cache, tonics_samples = {}, ({n: float(t) for n, t in zip(D.spk, prosody["tonics"]) if t > 0} if prosody is not None else {})

    def style_reference(fi_now, a_now):
        """Style vector of another window of the same recording (the style reference); zeros if none is usable."""
        if pnet is None or not pnet.style_dim:
            return None
        cands = [(int(f), int(x)) for f, x in np.concatenate([D.win[g] for g in ("unseen", "seen", "train") if len(D.win[g])])
                 if int(f) == fi_now and abs(int(x) - a_now) > 250]
        r = np.random.default_rng(fi_now * 7919 + a_now)
        for k in r.permutation(len(cands))[:12]:
            fj, aj = cands[k]
            f0j, vj, tj = prosody_net.file_prosody(D, fj, tonics_samples, pros_cache)
            t = prosody_net.window_targets(m, D, mean, std, fj, aj, tj, f0j, vj)
            if t is not None:
                return prosody_net.style_vector(*t[:4])
        return np.zeros(prosody_net.STYLE_DIM)

    def learned_tone(unit_ids, n_frames, style_ref=None):
        if pnet is not None:
            pst, pvo, _ = pnet.predict(np.asarray(unit_ids, np.int64), style_ref if pnet.style_dim else None)
            st = np.repeat(pst, unit_duration)[:n_frames]
            vo = np.repeat(pvo, unit_duration)[:n_frames]
            if len(st) < n_frames:
                st = np.pad(st, (0, n_frames - len(st)), mode="edge"); vo = np.pad(vo, (0, n_frames - len(vo)), mode="edge")
            return gaussian_filter1d(st, 2.0, mode="nearest"), gaussian_filter1d(vo, 1.0, mode="nearest")
        frame_ids = np.repeat(unit_ids, unit_duration)[:n_frames]
        if len(frame_ids) < n_frames:
            frame_ids = np.pad(frame_ids, (0, n_frames - len(frame_ids)), mode="edge")
        st = gaussian_filter1d(np.asarray(prosody["semitones"], np.float64)[frame_ids], 2.0, mode="nearest")
        vo = gaussian_filter1d(np.asarray(prosody["voiced"], np.float64)[frame_ids], 1.0, mode="nearest")
        return st, vo

    for g in ("unseen", "seen", "train"):
        W = D.win[g]
        for s in (rng.permutation(len(W)) if len(W) else []):
            if done >= n:
                if tone_rows:
                    rep = {"windows": len(tone_rows),
                           "correlation_model_predicted_vs_real_melody_semitones": float(np.nanmean([r[0] for r in tone_rows])),
                           "note": "1.0 = the model reproduces the unseen speaker's melody from the sounds alone; 0 = no relation. Audio files 11 and 12 use the REAL melody, file 13 uses the model's prediction."}
                    json.dump(rep, open(os.path.join(out, "tone_report.json"), "w"), indent=2)
                    print("tone report:", rep)
                open(os.path.join(sd, "READ_ME.txt"), "w").write(SAMPLE_GUIDE + "\n")
                json.dump(quality, open(os.path.join(out, "sample_quality.json"), "w"), indent=2)
                return
            fi, a = W[s]
            if a + L > len(D.mels[fi]):
                continue
            x = D.get(fi, a, mean, std, L)[None]
            ids, rec = quantize(m, x)
            content = rec[0]
            raw = preprocess.load_any(D.files[fi][1])[a * audio.HOP:(a + L - 1) * audio.HOP]
            src_f0, src_voicing = vocoder.frame_prosody(raw, len(content))
            tag = f"{g}W{done + 1}_{D.files[fi][0]}"
            outputs = [("00_unseen_original" if g == "unseen" else "00_source_original", raw)]
            st_real, tonic = vocoder.semitone_contour(src_f0) if (src_f0 > 0).sum() >= 10 else (None, None)
            st_model, vo_model = learned_tone(ids, len(content), style_reference(fi, a)) if ((prosody is not None or pnet is not None) and st_real is not None) else (None, None)
            if st_model is not None:
                both = (~np.isnan(st_real)) & (vo_model > 0.5)
                if both.sum() > 10 and np.std(st_real[both]) > 0 and np.std(st_model[both]) > 0:
                    tone_rows.append((float(np.corrcoef(st_real[both], st_model[both])[0, 1]),))
            for label, rv, ry in refs:
                from . import prosody_music
                seg_len = len(raw)
                start = _best_voiced_window(ry, seg_len / audio.SR)
                piece = ry[start:start + seg_len]
                outputs.append((f"R-{label}_10_reference_original", piece))
                if st_real is not None:
                    try:
                        v6, _meta = prosody_music.transfer_pitch_contour(piece, raw, audio.SR)
                        outputs.append((f"R-{label}_11_reference_sounds_with_unseen_tone", v6))
                    except ValueError:
                        pass
                    real_f0 = rv.contour_from_source(src_f0)
                    alpha = refvoice.warp_from_pitch(rv.median_f0, tonic)
                    w12 = rv.render(rv.warp_content(content, alpha), real_f0, src_voicing)
                    dist12 = float(rv.last_selection_distance)
                    outputs.append((f"R-{label}_12_unseen_words_in_reference_voice", w12))
                    outputs.append((f"R-{label}_14_same_as_12_without_vocal_tract_warp", rv.render(content, real_f0, src_voicing)))
                    if pausenet is not None:
                        sref = style_reference(fi, a)
                        act_f = prosody_net.file_inactive(D, fi, pros_cache)[a:a + len(content)]
                        sil_rows = content[act_f] if act_f.sum() > 3 else content[np.argsort(content.mean(1))[:5]]
                        tl = retime_with_model_pauses(content, real_f0, src_voicing, ids, act_f, unit_duration, pausenet, sref, sil_rows.mean(0))
                        if tl is not None:
                            c15, f15, v15 = tl
                            f15 = np.where(v15 > 0.5, np.where(f15 > 0, f15, np.median(real_f0[real_f0 > 0]) if (real_f0 > 0).any() else rv.median_f0), 0.0)
                            outputs.append((f"R-{label}_15_pauses_placed_by_model", rv.render(rv.warp_content(c15, alpha), f15, v15)))
                    quality[f"{tag}_R-{label}_12"] = {"selection_distance": round(dist12, 4),
                                                      "selection_distance_without_warp": round(float(rv.last_selection_distance), 4),
                                                      "vocal_tract_warp_alpha": round(alpha, 3),
                                                      "reference_seconds": round(float(rv.seconds), 1)}
                    if st_model is not None:
                        base = 2.0 ** (0.7 * np.log2(rv.median_f0) + 0.3 * np.log2(tonic))
                        model_f0 = vocoder.contour_to_f0(st_model, base, gain=0.9)
                        model_f0 = np.where(vo_model > 0.5, model_f0, 0.0)
                        outputs.append((f"R-{label}_13_unseen_words_tone_predicted_by_model", rv.render(rv.warp_content(content, alpha), model_f0, src_voicing)))
            if not refs:
                own_env = D.spec_means[fi] + D.offs[fi]
                own_mel = audio.smooth_log_mel(content * std + mean + own_env[None, :], sigma=0.55)
                outputs.append(("01_model_repeat_in_source_voice_no_reference_given", _render(own_mel, src_f0, src_voicing)))
            if extra:
                own_env = D.spec_means[fi] + D.offs[fi]
                own_mel = audio.smooth_log_mel(content * std + mean + own_env[None, :], sigma=0.55)
                outputs.append(("extra_model_repeat_in_source_voice", _render(own_mel, src_f0, src_voicing)))
                base_ref = refs[0][1] if refs else None
                if prior is not None:
                    u, r = int(prior["unit_stride"]), int(prior["stride"])
                    unit_seq = sound_prior.sample_unit_sequence(prior, int(np.ceil(L / max(1, u * r))), rng=rng)
                    fids = np.pad(np.repeat(unit_seq, max(1, u * r))[:L], (0, max(0, L - len(np.repeat(unit_seq, max(1, u * r))[:L]))), mode="edge")
                    gen = m.decode_units(fids)[:L]
                    hz = base_ref.median_f0 if base_ref else neutral_base
                    gf0, gv = vocoder.contour_from_unit_prosody(fids, prosody["semitones"], prosody["voiced"], hz) if prosody is not None else vocoder.stretch_prosody(np.full(4, hz), np.ones(4), L)
                    outputs.append(("extra_invented_sequence_prior", base_ref.render(gen, gf0, gv) if base_ref else _render(audio.smooth_log_mel(gen * std + mean, sigma=0.45), gf0, gv)))
                if memory is not None:
                    gids = memory.generate(int(np.ceil(L / max(1, unit_duration))), seed=done + 101, temperature=0.82, top_k=12)
                    fids = np.pad(np.repeat(gids, unit_duration)[:L], (0, max(0, L - len(np.repeat(gids, unit_duration)[:L]))), mode="edge")
                    gen = m.decode_units(fids)[:L]
                    hz = base_ref.median_f0 if base_ref else neutral_base
                    gf0, gv = vocoder.contour_from_unit_prosody(fids, prosody["semitones"], prosody["voiced"], hz) if prosody is not None else vocoder.stretch_prosody(np.full(4, hz), np.ones(4), L)
                    outputs.append(("extra_invented_sequence_neural_memory", base_ref.render(gen, gf0, gv) if base_ref else _render(audio.smooth_log_mel(gen * std + mean, sigma=0.45), gf0, gv)))
            for nm, w in outputs:
                z, _ = master.master(w, -23.0, -1.0)
                audio.wavfile.write(os.path.join(sd, f"{tag}_{nm}.wav"), audio.SR, (z * 32767).astype(np.int16))
            done += 1
    if tone_rows:
        rep = {"windows": len(tone_rows), "correlation_model_predicted_vs_real_melody_semitones": float(np.nanmean([r[0] for r in tone_rows]))}
        json.dump(rep, open(os.path.join(out, "tone_report.json"), "w"), indent=2)
    open(os.path.join(sd, "READ_ME.txt"), "w").write(SAMPLE_GUIDE + "\n")
    json.dump(quality, open(os.path.join(out, "sample_quality.json"), "w"), indent=2)


def retime_with_model_pauses(content, f0, voicing, ids, inactive, unit_duration, pausenet, style, silence_frame):
    """Drop the source's own pauses and put the pause model's pauses in their place.

    Returns (content, f0, voicing) of the new timeline, or None if the window has too few speech units."""
    ids = np.asarray(ids).reshape(-1)
    n_units = len(ids)
    step = int(unit_duration)
    silent = np.array([float(np.mean(inactive[j * step:(j + 1) * step])) >= 0.75 for j in range(n_units)])
    keep = np.flatnonzero(~silent)
    if len(keep) < 20:
        return None
    p, dur = pausenet.predict(np.asarray(ids)[keep], style)
    c_out, f_out, v_out = [], [], []
    for r, j in enumerate(keep):
        sl = slice(j * step, (j + 1) * step)
        c_out.append(content[sl]); f_out.append(f0[sl]); v_out.append(voicing[sl])
        if r < len(keep) - 1 and p[r] > pausenet.threshold:
            k = int(max(2, round(float(dur[r]) / 0.016)))
            c_out.append(np.repeat(silence_frame[None, :], k, axis=0)); f_out.append(np.zeros(k)); v_out.append(np.zeros(k))
    return np.concatenate(c_out), np.concatenate(f_out), np.concatenate(v_out)


def reference_clips(D, names, out, seconds=90.0):
    """Cut the most continuously voiced stretch of each named speaker's recording and save it as a reference voice clip."""
    paths = []
    for name in names:
        files = [p for sp, p in D.files if sp == name]
        if not files:
            raise SystemExit(f"--reference-speaker {name}: no usable audio for that speaker")
        y = preprocess.load_any(sorted(files)[-1])
        start = _best_voiced_window(y, min(seconds, len(y) / audio.SR))
        clip = y[start:start + int(seconds * audio.SR)]
        d = os.path.join(out, "reference_clips"); os.makedirs(d, exist_ok=True)
        p = os.path.join(d, f"{name}.wav")
        audio.wavfile.write(p, audio.SR, (np.clip(clip, -1, 1) * 32767).astype(np.int16))
        paths.append(p)
    return paths


def excluded_folders(D):
    names = set(getattr(D, "excluded", []))
    for r in getattr(D, "audio_root", []):
        if os.path.isdir(r):
            for d in sorted(os.listdir(r)):
                if os.path.exists(os.path.join(r, d, ".situation")):
                    names.add(d)
    return names


def run_info(a, D, fresh, steps_done):
    import subprocess
    sha = os.environ.get("GITHUB_SHA") or ""
    if not sha:
        try:
            sha = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, timeout=5).stdout.strip()
        except Exception:
            sha = ""
    info = {"pipeline_generation": generation.GENERATION, "git_commit": sha or "unknown",
            "fresh_start": bool(fresh), "training_step_at_end_of_this_run": int(steps_done),
            "train_speakers": list(D.spk), "unseen_speakers": list(D.held_spk),
            "extra_training_voices_from_fleurs": sorted(x for x in D.spk if x.startswith("fleurs_")), "excluded_folders": sorted(excluded_folders(D)),
            "reference_voices": list(a.reference_speaker or []) + ([a.reference_voice] if isinstance(a.reference_voice, str) else list(a.reference_voice or [])),
            "samples": "out/samples/ (see READ_ME.txt)"}
    os.makedirs(a.out, exist_ok=True)
    json.dump(info, open(os.path.join(a.out, "RUN_INFO.json"), "w"), indent=2)
    print("=" * 72)
    print(f"PIPELINE {generation.GENERATION} | commit {info['git_commit'][:10]} | {'FRESH START' if fresh else 'continuing a checkpoint of this generation'}")
    print(f"train: {info['train_speakers']}  unseen: {info['unseen_speakers']}  excluded: {info['excluded_folders']}")
    print("=" * 72)


def train_prosody_net(m, D, mean, std, a):
    """Tone and pause models on the learned units, trained on the training voices only, tested on seen and unseen voices.

    Tone: trained with and without a style reference (the style vector of another window of the same speaker), so every run
    states what the style reference adds. Pauses: where the speaker breaks and for how long, from the speech units alone."""
    z = np.load(os.path.join(a.out, "prosody_memory.npz"))
    tonics = {n: float(t) for n, t in zip(D.spk, z["speaker_tonic_hz"]) if t > 0}
    tr = prosody_net.collect(m, D, mean, std, tonics, "train", max_windows=3000)
    if tr is None:
        return (None, None), {"status": "no training windows"}
    plain = prosody_net.ProsodyNet(a.K)
    net = prosody_net.ProsodyNet(a.K, style_dim=prosody_net.STYLE_DIM)
    rep = {"training_windows": int(len(tr["ids"]))}
    rep["without_style_training"] = plain.fit(tr["ids"], tr["st"], tr["vo"], tr["en"], steps=a.prosody_steps)
    rep["with_style_training"] = net.fit(tr["ids"], tr["st"], tr["vo"], tr["en"], tr["style"], steps=a.prosody_steps)
    mem_semitones = np.asarray(z["unit_tonic_relative_semitones"], np.float64)
    pdata = pause_net.pause_data(tr)
    pnet = None
    prep = {"status": "not enough pause examples"}
    if pdata is not None and len(pdata["ids"]) >= 50:
        pnet = pause_net.PauseNet(a.K)
        prep = {"training_sequences": int(len(pdata["ids"])), "training": pnet.fit(pdata, steps=a.prosody_steps)}
    for g in ("seen", "unseen"):
        d = prosody_net.collect(m, D, mean, std, tonics, g, max_windows=800)
        if d is None:
            continue
        mask = d["vo"] > 0.5
        base = mem_semitones[d["ids"]]
        rep[f"validation_{g}"] = {
            "with_style_reference": net.evaluate(d["ids"], d["st"], d["vo"], d["en"], d["style"]),
            "without_style_reference": plain.evaluate(d["ids"], d["st"], d["vo"], d["en"]),
            "per_unit_average_baseline_correlation": float(np.corrcoef(base[mask], d["st"][mask])[0, 1]) if mask.sum() > 20 and base[mask].std() > 0 else None}
        if pnet is not None:
            vd = pause_net.pause_data(d)
            if vd is not None:
                prep[f"validation_{g}"] = pnet.evaluate(vd)
    net.save(os.path.join(a.work, "ckpt", f"prosody_net_{generation.GENERATION}.npz"))
    json.dump(rep, open(os.path.join(a.out, "prosody_net_report.json"), "w"), indent=2)
    if pnet is not None:
        pnet.save(os.path.join(a.work, "ckpt", f"pause_net_{generation.GENERATION}.npz"))
    json.dump(prep, open(os.path.join(a.out, "pause_net_report.json"), "w"), indent=2)
    print("prosody net:", json.dumps(rep)); print("pause net:", json.dumps(prep))
    return (net, pnet), rep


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
    ap.add_argument("--train-speakers", nargs="*", default=[], help="explicit speaker folders used for training")
    ap.add_argument("--held-out-speakers", nargs="*", default=[], help="explicit speaker folders excluded from training and used only for unseen-voice validation")
    ap.add_argument("--reference-voice", nargs="+", default=None, help="optional owner reference recording used only for experimental spectral-profile/register rendering and the V6 PSOLA sample; not verified voice identity transfer and not added to training data")
    ap.add_argument("--reference-speaker", nargs="*", default=[], help="use a 90 s clip of these (training) speakers as reference voices, e.g. speaker2 speaker3")
    ap.add_argument("--roles", help="data/roles.json: who trains, who is unseen, which voices are references, which folders are not speakers")
    ap.add_argument("--fresh", action="store_true", help="delete every old checkpoint/cache in --work and train from scratch (checkpoints of another pipeline generation are always deleted)")
    ap.add_argument("--extra-samples", action="store_true", help="also write extra_* files: model repeat in source voice and sequences the model invents without input")
    ap.add_argument("--prosody-steps", type=int, default=1500, help="neural prosody model (sentence-level tonic-relative melody) training steps")
    ap.add_argument("--memory-steps", type=int, default=3000, help="CPU neural acoustic-unit sequence-memory training steps")
    ap.add_argument("--memory-context", type=int, default=16, help="number of previous acoustic units used by the sequence memory")
    ap.add_argument("--music-prob", type=float, default=0.0); ap.add_argument("--music-snr", nargs=2, type=float, default=[3.0, 25.0])
    a = ap.parse_args(argv)
    t_start = time.time()
    prob = a.situation_prob if a.situation_prob > 0 else a.music_prob; as_is = a.situation_prob > 0
    if prob > 0:
        ap.error("voice-only Stage 1 does not accept music/effect mixtures; set --situation-prob 0 and --music-prob 0")
    roles = None
    if a.roles:
        roles = roles_mod.load(a.roles)
        extra = roles_mod.extra_speakers(roles)
        a.audio = list(a.audio) if not isinstance(a.audio, str) else [a.audio]
        for root in roles["extra_train_roots"]:
            if os.path.isdir(root) and root not in a.audio:
                a.audio.append(root)
        a.train_speakers = (a.train_speakers or roles["train"]) + extra
        a.held_out_speakers = a.held_out_speakers or roles["unseen"]
        a.reference_speaker = a.reference_speaker or roles["reference"]
        roles_mod.check_audio(roles, a.audio if isinstance(a.audio, str) else a.audio[0])
    fresh = generation.ensure_fresh(a.work, force=a.fresh)
    D = Data(a.audio, a.work, a.denoise, train_speakers=a.train_speakers, excluded=(roles or {}).get("excluded", ()),
             held_out_speakers=a.held_out_speakers); D.as_is = False
    if a.no_train:
        a.minutes = 0
    m, mean, std, step = train(D, a.work, a.K, a.stride, a.minutes, a.steps, t_start, levels=a.levels, smooth=a.smooth, unit_stride=a.unit_stride, music_prob=prob, as_is=as_is)
    evaluate(m, D, mean, std, a.out, step)
    run_info(a, D, fresh, step)
    rp = os.path.join(a.out, "report.txt")
    if os.path.exists(rp):
        head = f"PIPELINE {generation.GENERATION} | {'FRESH START' if fresh else 'continued a checkpoint of this generation'} | train {list(D.spk)} | unseen {list(D.held_spk)} | excluded {sorted(excluded_folders(D))}\n"
        open(rp, "w").write(head + open(rp).read())
    prior = sound_prior.fit_unit_prior(m, D, mean, std,
        os.path.join(a.work, "ckpt", f"sound_prior_{generation.GENERATION}.npz"))
    evaluate_prior = {"training_sequences": int(prior["sequences"]),
                      "unit_stride": int(prior["unit_stride"]), "stride": int(prior["stride"])}
    json.dump(evaluate_prior, open(os.path.join(a.out, "sound_prior_report.json"), "w"), indent=2)
    # Explicit acoustic-unit matrices: token prototypes, token-to-token similarity,
    # per-speaker unit distributions and transition counts. Held-out speakers are excluded.
    acoustic_report = unit_analysis.analyze_units(m, D, mean, std, a.out)
    prosody_report = prosody_memory.build_prosody_memory(m, D, mean, std, a.out)
    try:
        (pnet, pausenet), _ = train_prosody_net(m, D, mean, std, a)
    except Exception:
        import traceback
        pnet = pausenet = None
        open(os.path.join(a.out, "PROSODY_NET_FAILED.txt"), "w").write(traceback.format_exc())
        print("prosody net failed (the run goes on without it): see out/PROSODY_NET_FAILED.txt")
    sequences = unit_memory.collect_sequences(m, D, mean, std, group="train")
    memory = unit_memory.UnitSequenceMemory(a.K, context=a.memory_context)
    memory_report = memory.initialize_from_similarity(
        np.asarray(acoustic_report["unit_acoustic_prototype_cosine_similarity"], np.float32))
    memory_report["acoustic_embedding_initialization"] = memory_report.pop("method")
    memory_report["prosody_memory_artifact"] = "prosody_memory.npz"
    memory_report["prosody_memory_status"] = "tonic-relative unit pitch prototypes saved and used as the pitch contour of generated listening samples (vocoder.contour_from_unit_prosody); not yet used to condition sequence prediction"
    memory_report.update(memory.fit(sequences, steps=a.memory_steps))
    # Evaluation-only sequence windows: these are never passed to fit().
    memory_report["validation_seen"] = memory.evaluate(
        unit_memory.collect_sequences(m, D, mean, std, group="seen", max_windows=3000))
    memory_report["validation_unseen_speaker"] = memory.evaluate(
        unit_memory.collect_sequences(m, D, mean, std, group="unseen", max_windows=3000))
    memory_path = os.path.join(a.work, "ckpt", f"unit_memory_{generation.GENERATION}.npz")
    memory.save(memory_path, memory_report)
    with open(os.path.join(a.out, "unit_memory_report.json"), "w") as f:
        json.dump(memory_report, f, indent=2)
    refs_list = [a.reference_voice] if isinstance(a.reference_voice, str) else list(a.reference_voice or [])
    refs_list += reference_clips(D, a.reference_speaker, a.out)
    prosody = prosody_memory.load_prosody_memory(os.path.join(a.out, "prosody_memory.npz"))
    try:
        samples(m, D, mean, std, a.out, a.samples, reference_voice=refs_list, prior=prior, memory=memory, prosody=prosody, extra=a.extra_samples, pnet=pnet, pausenet=pausenet)
        refs_map = {_label(p): p for p in refs_list}
        genders = (roles or {}).get("genders", {})
        try:
            evalmetrics.evaluate_samples(os.path.join(a.out, "samples"), refs_map, genders, os.path.join(a.out, "eval_report.json"))
        except Exception:
            import traceback
            open(os.path.join(a.out, "EVAL_FAILED.txt"), "w").write(traceback.format_exc())
        provenance.write_manifest(os.path.join(a.out, "samples"), references=refs_map)
    except Exception:
        import traceback
        msg = traceback.format_exc()
        os.makedirs(a.out, exist_ok=True)
        open(os.path.join(a.out, "SAMPLES_FAILED.txt"), "w").write(msg)
        print("!" * 72 + "\nLISTENING SAMPLES FAILED (training, checkpoint and reports are saved): see out/SAMPLES_FAILED.txt\n" + msg + "!" * 72)
    if os.path.exists(os.path.join(a.work, "train_log.tsv")):
        import shutil; shutil.copy(os.path.join(a.work, "train_log.tsv"), os.path.join(a.out, "train_log.tsv"))
    print("done; results in", a.out)


if __name__ == "__main__":
    main()
