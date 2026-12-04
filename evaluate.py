import json, sys, numpy as np
from voicelab import data, audio, text, infer
sys.path.insert(0, ".")
ckpt = "/home/claude/run/ckpt/latest.npz"
data.make_synthetic_corpus("/home/claude/run/heldout", n_utts=40, seed=999)   # unseen char sequences
data.prepare("/home/claude/run/heldout")
model, mean, std = infer.load_model(ckpt)
corp = data.Corpus("/home/claude/run/heldout")
rows = [json.loads(l) for l in open("/home/claude/run/heldout/manifest.jsonl", encoding="utf-8")]

# 1) teacher-forced mel error vs trivial baseline, 2) full text-only synthesis (predicted durations)
l1, base, dur_err, cmp_ = [], [], [], []
for (tok, du, mel), r in zip(corp.items, rows):
    t = tok[None]; tm = np.ones(t.shape)
    loss, lm, ld = model.loss(t, tm, du[None], mel[None])
    l1.append(lm); base.append(np.abs(mel - 0).mean())          # baseline: always predict the mean mel
    ref_tok, ref_du, ref_mel = corp.items[0]
    pm, pd = model.infer(list(tok), ref_mel=ref_mel,
                         ref_frames_per_token=float(ref_du[1:-1].mean()))
    dur_err.append(abs(int(pd.sum()) - int(du.sum())) / du.sum())
    n = min(len(pm), len(mel))
    cmp_.append(np.abs(pm[:n] - mel[:n]).mean())
print(f"held-out mel L1 (teacher durations): {np.mean(l1):.3f}   mean-mel baseline: {np.mean(base):.3f}")
print(f"held-out mel L1 (text only, predicted durations): {np.mean(cmp_):.3f}")
print(f"total-length error from predicted durations: {100*np.mean(dur_err):.1f}%")

# text sensitivity: two different sentences with the same structure
a, b = rows[0]["text"], rows[1]["text"]
ref_tok, ref_du, ref_mel = corp.items[0]
style_ref = dict(ref_mel=ref_mel, ref_frames_per_token=float(ref_du[1:-1].mean()))
wa, la, da = infer.synthesize(model, mean, std, a, **style_ref)
wb, lb, db = infer.synthesize(model, mean, std, b, **style_ref)
n = min(len(la), len(lb))
print("sentences:", a, "|", b)
print(f"mel distance between the two outputs: {np.abs(la[:n]-lb[:n]).mean():.3f} (log-mel units)")
# does the generated audio, re-analysed, match the true audio's mel?
re = audio.log_mel(wa)
true = audio.log_mel(audio.read_wav(rows[0]["wav"]))
n = min(len(re), len(true), len(la))
print(f"re-analysed Griffin-Lim audio vs predicted mel: {np.abs(re[:n]-la[:n]).mean():.3f}; vs TRUE recording mel: {np.abs(re[:n]-true[:n]).mean():.3f}")
audio.write_wav("/home/claude/run/gen_A.wav", wa); audio.write_wav("/home/claude/run/gen_B.wav", wb)
audio.write_wav("/home/claude/run/true_A.wav", audio.read_wav(rows[0]["wav"]))
