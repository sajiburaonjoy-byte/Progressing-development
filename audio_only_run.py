"""Audio-only stage: select vocal-dominant segments of a recording, then learn discrete sound units with a VQ auto-encoder.
usage: audio_only_run.py WORKDIR STEPS      (re-run to continue training; checkpoints are resumable)"""
import json, os, sqlite3, sys, time
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from voicelab import audio, nn, profile
from voicelab.unitlab import UnitAE

W = sys.argv[1]; STEPS = int(sys.argv[2]); VDS = "/home/claude/vdsvid"; os.makedirs(W, exist_ok=True)
HOP_S = audio.HOP / audio.SR

# ---------- 1. select vocal-dominant segments ----------
if not os.path.exists(f"{W}/data.npz"):
    from scipy.io import wavfile
    sr, y = wavfile.read(f"{VDS}/processed/recording_1_clean.wav"); y = y.astype(np.float64) / (32768 if y.dtype.kind == "i" else 1)
    raw = audio.read_wav("/home/claude/vid/mono16k.wav")
    lm = audio.log_mel(y); n = len(lm)
    tt, f0, _ = profile.yin(y)                                              # voicing from the cleaned audio
    vf = np.interp(np.arange(n) * HOP_S, tt, (f0 > 0).astype(float)) > 0.5
    f0f = np.interp(np.arange(n) * HOP_S, tt, f0)
    lvl = 10 * np.log10(np.exp(lm).mean(1) ** 2 + 1e-12)
    c = sqlite3.connect(f"{VDS}/vds.sqlite")
    segs = [(a, b) for a, b in c.execute("select start_sample,end_sample from segments order by start_sample")]
    # non-vocal stretches = >= 1 s of loud but never-voiced sound (music stings, effects); consonants are short, so they never qualify
    rms10 = np.array([20 * np.log10(np.sqrt((y[k:k + 640] ** 2).mean()) + 1e-9) for k in (np.arange(len(f0)) * 160)])
    v10 = f0 > 0; loud10 = rms10 > np.median(rms10[v10]) - 30; w = 50
    nv = np.array([(loud10[k:k + w].mean() > 0.8) and (v10[k:k + w].mean() < 0.1) for k in range(0, len(f0) - w, w)])
    bad, k = [], 0
    while k < len(nv):
        if nv[k]:
            j = k
            while j + 1 < len(nv) and nv[j + 1]: j += 1
            if j - k + 1 >= 2: bad.append((k * 0.5, (j + 1) * 0.5))
            k = j + 1
        else: k += 1
    print("non-vocal stretches (>=1 s, seconds):", [(round(a, 1), round(b, 1)) for a, b in bad])
    keep, why = [], {"too_short": 0, "low_voicing": 0, "non_vocal_stretch": 0, "odd_pitch": 0, "clipping": 0}
    med_f0 = []
    for a, b in segs:
        i, j = a // audio.HOP, min(n, b // audio.HOP)
        if j - i < 130: why["too_short"] += 1; continue
        v = vf[i:j]; fv = f0f[i:j][v]
        if v.mean() < 0.25: why["low_voicing"] += 1; continue
        if any(a / audio.SR < e and s < b / audio.SR for s, e in bad): why["non_vocal_stretch"] += 1; continue
        if (np.abs(raw[a:b]) >= 0.999).sum() > 3: why["clipping"] += 1; continue
        med_f0.append(np.median(fv)); keep.append((i, j))
    med_f0 = np.array(med_f0); ok = (med_f0 > 0.75 * np.median(med_f0)) & (med_f0 < 1.35 * np.median(med_f0))
    why["odd_pitch"] = int((~ok).sum()); keep = [k for k, o in zip(keep, ok) if o]
    tot = sum(b - a for a, b in segs) * 1.0 / audio.HOP; kept = sum(j - i for i, j in keep)
    print(f"segments: {len(segs)} -> kept {len(keep)} ({100*kept/tot:.0f}% of the segment time, {kept*HOP_S/60:.1f} min). Dropped: {why}")
    mel_all = np.concatenate([lm[i:j] for i, j in keep]); mean, std = mel_all.mean(0), mel_all.std(0) + 1e-3
    np.savez(f"{W}/data.npz", mel=((lm - mean) / std).astype(np.float32), mean=mean, std=std, keep=np.array(keep), vf=vf, f0=f0f, y=y)
D = np.load(f"{W}/data.npz"); mel, keep = D["mel"], D["keep"]
held = keep[::10]; train = np.array([k for k in keep if not any((k == h).all() for h in held)])
print(f"train segments {len(train)}, held-out {len(held)}")

# ---------- 2. train ----------
S = int(os.environ.get("STRIDE", "1")); K_ = int(os.environ.get("K", "96"))
m = UnitAE(stride=S, K=K_); opt = nn.Adam(m.p); step = 0; ck = f"{W}/unitae_s{S}_k{K_}.npz"
if os.path.exists(ck): step = m.load(ck, opt)["step"]
rng = np.random.default_rng(step); T = 128
lens = np.array([j - i for i, j in train], float); pr = lens / lens.sum()
def batch(bs=8):
    out = []
    for s in rng.choice(len(train), bs, p=pr):
        i, j = train[s]; a = rng.integers(i, j - T + 1); out.append(mel[a:a + T])
    return np.stack(out)
t0 = time.time(); count = np.zeros(m.cfg["K"]); end = step + STEPS
while step < end:
    x = batch(); loss, l1, idx = m.loss(x); loss.backward()
    opt.step(1e-3 * min(1.0, (step + 1) / 100), clip=1.0); step += 1
    count += np.bincount(idx.ravel(), minlength=m.cfg["K"])
    if step % 100 == 0 and step <= 2500:
        z = m.encode(x).data.reshape(-1, m.cfg["dz"]); dead = m.revive_dead(count, z, rng); count[:] = 0
        if dead and step % 500 == 0: print(f"   revived {dead} unused codes")
    if step % 250 == 0:
        print(f"step {step}  recon L1 {l1:.3f}  ({time.time()-t0:.0f}s)", flush=True); m.save(ck, opt, step)
m.save(ck, opt, step)
print("trained to step", step)
