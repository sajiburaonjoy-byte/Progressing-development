"""Does ONE model cope with recordings in different styles (register, speed, loudness, room noise)?
Compares a plain model with a style-conditioned model on synthetic styles that mimic the difference
between two real recordings (pitch +27%, faster, louder, noisier)."""
import json, os, shutil, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from voicelab import audio, data, infer, text, train

R = sys.argv[1] if len(sys.argv) > 1 else "/home/claude/run_style"
STYLES = {
    "neutral": dict(),
    "bright_fast": dict(f0=1.27, formant=1.06, speed=0.75, gain=1.3, noise=0.006),
    "low_slow": dict(f0=0.85, formant=0.97, speed=1.3, gain=0.8, noise=0.003),
}
shutil.rmtree(R, ignore_errors=True)
for split, n, seed0 in (("train", 100, 0), ("held", 15, 500)):
    for k, (name, st) in enumerate(STYLES.items()):
        data.make_synthetic_corpus(f"{R}/{split}", n, seed0 + 10 * k + 1, write_durs=True, style=st, style_name=name, prefix=f"{name[:2]}{k}_", append=k > 0)
data.prepare(f"{R}/train")
shutil.copy(f"{R}/train/stats.npz", f"{R}/held/stats.npz"); data.prepare(f"{R}/held")
held = data.Corpus(f"{R}/held")
rows = [json.loads(l) for l in open(f"{R}/held/manifest.jsonl", encoding="utf-8")]
sty = np.array([r["style"] for r in rows])[: len(held)]

models = {}
for name, cfg in (("plain", dict(style=False)), ("style", dict(style=True))):
    m, _ = train.run(f"{R}/train", f"{R}/ck_{name}", 2500, quiet=True, save_every=500, cfg=cfg)
    models[name] = m

rng = np.random.default_rng(0)
def log_rate(du): return np.log(max(1.0, du[1:-1].mean()))
print(f"{'':12s}{'mel L1 (true durations)':>26s}{'total-length error':>22s}")
for name, m in models.items():
    l1 = {s: [] for s in STYLES}; le = {s: [] for s in STYLES}
    for i, (tok, du, mel) in enumerate(held.items):
        s = sty[i]; t = tok[None]; tm = np.ones(t.shape)
        ref = None; frames_per_tok = None
        if m.cfg["style"]:                                   # reference = ANOTHER held-out clip of the same style
            j = rng.choice([k for k in range(len(held)) if sty[k] == s and k != i])
            rm = held.items[j][2][None]; ref = (rm, np.ones((1, rm.shape[1], 1)), np.array([log_rate(held.items[j][1])]))
            frames_per_tok = float(held.items[j][1][1:-1].mean())
        l1[s].append(m.loss(t, tm, du[None], mel[None], ref=ref)[1])
        pm, pd = m.infer(list(tok), ref_mel=None if ref is None else held.items[j][2], ref_frames_per_token=frames_per_tok)
        le[s].append(abs(pd.sum() - du.sum()) / du.sum())
    print(f"{name:12s}" + "   ".join(f"{s}: {np.mean(l1[s]):.3f}" for s in STYLES) + f"   | len err % " + " ".join(f"{100*np.mean(le[s]):.0f}" for s in STYLES))
    print(f"{'':12s}mean mel L1 {np.mean(sum(l1.values(), [])):.3f}")
# controllability: same text, reference clip of style k -> compare with the TRUE rendering in style j
print("\ncontrol test (style model): rows = reference style given, cols = style of the truth; mel L1 (lower = better match)")
S = list(STYLES)
sents = ["".join(rng.choice(data._LETTERS, 3)) + " " + "".join(rng.choice(data._LETTERS, 4)) for _ in range(12)]
M = np.zeros((3, 3)); P = np.zeros((3, 3))
mean, std = held.mean, held.std
for sent in sents:
    base = [int(x) for x in rng.integers(4, 9, len(sent))]
    truth = {}
    for si, (nm, st) in enumerate(STYLES.items()):
        stt = dict(data.NEUTRAL, **st); r2 = np.random.default_rng(7)
        durs = [5] + [max(2, int(round((b if c != " " else 4) * stt["speed"]))) for b, c in zip(base, sent)] + [5]
        wav = np.concatenate([data._silence(5, r2, stt["noise"])] + [data.synth_char(c, d, r2, stt) for c, d in zip(sent, durs[1:-1])] + [data._silence(5, r2, stt["noise"])])
        mel = (audio.log_mel(wav)[: sum(durs)] - mean) / std; truth[nm] = (np.array(durs), mel)
    tok = np.array(text.encode(sent))
    for ri, rn in enumerate(S):
        rm = held.items[[k for k in range(len(held)) if sty[k] == rn][0]]
        ref = (rm[2][None], np.ones((1, len(rm[2]), 1)), np.array([log_rate(rm[1])]))
        for ti, tn in enumerate(S):
            du, mel = truth[tn]
            if len(mel) < du.sum(): continue
            M[ri, ti] += models["style"].loss(tok[None], np.ones((1, len(tok))), du[None], mel[None], ref=ref)[1] / len(sents)
            P[ri, ti] += models["plain"].loss(tok[None], np.ones((1, len(tok))), du[None], mel[None])[1] / len(sents)
print("            truth:  " + "  ".join(f"{s:>11s}" for s in S))
for ri, rn in enumerate(S): print(f"ref {rn:12s}" + "  ".join(f"{M[ri,ti]:11.3f}" for ti in range(3)))
print("plain model (cannot be told the style), per truth style:", " ".join(f"{P[0,ti]:.3f}" for ti in range(3)))
