"""What did the audio-only model learn?  usage: audio_only_eval.py WORKDIR OUTDIR"""
import os, sys, time
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from voicelab import audio, master, nn, vocoder
from voicelab.unitlab import UnitAE

W, OUT = sys.argv[1], sys.argv[2]; os.makedirs(OUT, exist_ok=True)
D = np.load(f"{W}/data.npz"); mel, keep, mean, std, vf, y = D["mel"], D["keep"], D["mean"], D["std"], D["vf"], D["y"]
held = keep[::10]; train = np.array([k for k in keep if not any((k == h).all() for h in held)])
S = int(os.environ.get("STRIDE", "1")); K_ = int(os.environ.get("K", "96"))
m = UnitAE(stride=S, K=K_); opt = nn.Adam(m.p); print(f"model stride {S} ({S*16} ms per unit), K={K_}, step", m.load(f"{W}/unitae_s{S}_k{K_}.npz", opt)["step"])
K = m.cfg["K"]
Xh = np.concatenate([mel[i:j] for i, j in held]); Xt = np.concatenate([mel[i:j] for i, j in train])

# ---- reconstruction error on held-out segments (normalised log-mel, mean abs error) ----
def recon_vq(model, use_vq=True):
    errs = []
    for i, j in held:
        x = mel[i:j][None]
        with nn.no_grad():
            z = model.encode(x)
            if use_vq:
                E = model.p["E"].data; zf = z.data[0]; idx = ((zf ** 2).sum(1, keepdims=True) - 2 * zf @ E.T + (E ** 2).sum(1)[None]).argmin(1)
                out = model.decode(nn.Tensor(E[idx][None])).data[0]
            else:
                out = model.decode(z).data[0]
        errs.append(np.abs(out - mel[i:j][:len(out)]).mean())
    return float(np.mean(errs))
# continuous auto-encoder: same network, no codebook (how much does the 1-of-K bottleneck cost?)
ca = UnitAE(seed=3, stride=S); copt = nn.Adam(ca.p); cstep = 0
if os.path.exists(f"{W}/contae_s{S}.npz"): cstep = ca.load(f"{W}/contae_s{S}.npz", copt)["step"]
rng = np.random.default_rng(5); T = 128; lens = np.array([j - i for i, j in train], float); pr = lens / lens.sum()
t0 = time.time()
while cstep < 3000:
    x = np.stack([mel[a:a + T] for a in [rng.integers(train[s][0], train[s][1] - T + 1) for s in rng.choice(len(train), 8, p=pr)]])
    l, _, _ = ca.loss(x, use_vq=False); l.backward(); copt.step(1e-3 * min(1, (cstep + 1) / 100), clip=1.0); cstep += 1
    if cstep % 1000 == 0: ca.save(f"{W}/contae_s{S}.npz", copt, cstep)
if time.time() - t0 > 1: print(f"(trained continuous baseline in {time.time()-t0:.0f}s)")
# k-means with the same number of codes, directly on mel frames
sub = Xt[rng.choice(len(Xt), 30000, replace=False)]; C = sub[rng.choice(len(sub), K, replace=False)].copy()
for _ in range(15):
    a = ((sub ** 2).sum(1, keepdims=True) - 2 * sub @ C.T + (C ** 2).sum(1)[None]).argmin(1)
    for k in range(K):
        if (a == k).any(): C[k] = sub[a == k].mean(0)
ak = ((Xh ** 2).sum(1, keepdims=True) - 2 * Xh @ C.T + (C ** 2).sum(1)[None]).argmin(1)
print("\nheld-out reconstruction error (mean |difference| of normalised log-mel; lower = better)")
print(f"   predict the average frame (no information)      {np.abs(Xh).mean():.3f}")
print(f"   k-means, {K} codes, directly on mel frames          {np.abs(Xh - C[ak]).mean():.3f}")
print(f"   our audio-only model, {K} discrete units            {recon_vq(m):.3f}")
print(f"   same network without the discrete bottleneck    {recon_vq(ca, False):.3f}")

# ---- the units ----
U = [m.units(mel[i:j][None]) for i, j in held]; allu = np.concatenate(U)
cnt = np.bincount(allu, minlength=K); p = cnt / cnt.sum(); perp = float(np.exp(-(p[p > 0] * np.log(p[p > 0])).sum()))
runs = []
for u in U:
    b = np.flatnonzero(np.diff(u)) + 1; seg = np.split(u, b); runs += [len(s) for s in seg]
runs = np.array(runs)
print(f"\nunits used on held-out audio: {int((cnt>0).sum())} of {K}; effective number (perplexity) {perp:.0f}")
print(f"unit run length: mean {runs.mean():.1f} frames = {runs.mean()*16:.0f} ms, median {np.median(runs):.0f}; runs of exactly 1 frame (flicker): {100*(runs==1).mean():.0f}%")
E = m.p["E"].data; protos = {}
fc = np.array([audio._m2h(0)] * 1)  # placeholder
hz = audio._m2h(np.linspace(audio._h2m(audio.FMIN), audio._h2m(audio.FMAX), 66))[1:-1]
Xall = np.concatenate([mel[i:j] for i, j in keep]); uall = np.concatenate([m.units(mel[i:j][None]) for i, j in keep]); vall = np.concatenate([vf[i:j] for i, j in keep])
lvl_all = (Xall * std + mean).mean(1); sil_thr = np.percentile(lvl_all, 12)
rows = []
for k in range(K):
    sel = uall == k
    if sel.sum() < 30: continue
    lm = (Xall[sel] * std + mean).mean(0); mag = np.exp(lm); cen = float((mag * hz).sum() / mag.sum()); lv = float(lm.mean()); vo = float(vall[sel].mean())
    cls = "silence" if lv < sil_thr else ("fricative-like" if cen > 2500 and vo < 0.3 else ("vowel/sonorant-like" if vo > 0.7 and cen < 1800 else "other (stops, nasals, transitions)"))
    rows.append((k, 100 * sel.mean(), cen, vo, cls))
tot = {}
for k, sh, cen, vo, cls in rows: tot[cls] = tot.get(cls, [0, 0]); tot[cls][0] += 1; tot[cls][1] += sh
print("\nwhat kinds of sounds the units turned out to be (decided only from their acoustics, no text):")
for cls, (nu, sh) in sorted(tot.items(), key=lambda t: -t[1][1]): print(f"   {cls:38s} {nu:3d} units, {sh:4.1f}% of all frames")
print("most frequent units:  id  share  centroid  voiced  class")
for k, sh, cen, vo, cls in sorted(rows, key=lambda r: -r[1])[:8]: print(f"   {k:3d}  {sh:4.1f}%  {cen:6.0f} Hz  {vo:4.2f}  {cls}")
u0 = U[0]; b = np.flatnonzero(np.diff(u0)) + 1; seg = np.split(u0, b)
print("\nfirst 30 unit-runs of one held-out segment (id x frames):", " ".join(f"u{s[0]}x{len(s)}" for s in seg[:30]))

# ---- listening files: original / decoded from the discrete units / each frame replaced by its unit's average ----
protos = np.stack([(Xall[uall == k].mean(0) if (uall == k).sum() else E[0] * 0) for k in range(K)])
for n, (i, j) in enumerate([h for h in held if h[1] - h[0] >= 260][:2]):
    a = i + 5; b2 = a + 248; x = mel[a:b2][None]; u = m.units(x)
    dec = m.decode_units(u); proto = protos[u]
    orig = y[a * audio.HOP:(b2 - 1) * audio.HOP]
    clip_prosody = vocoder.frame_prosody(orig, b2 - a)
    outs = {"1_original_cleaned": orig,
            "2_from_discrete_units_decoder": vocoder.render(dec * std + mean, *clip_prosody),
            "3_unit_averages_only": vocoder.render(proto * std + mean, *clip_prosody)}
    for k, w in outs.items():
        z, _ = master.master(w, -18.0, -1.0); audio.wavfile.write(f"{OUT}/units_test_clip{n+1}_{k}.wav", audio.SR, (z * 32767).astype(np.int16))
print("wrote listening files to", OUT)
