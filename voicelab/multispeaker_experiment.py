"""Pre-train on several voices in several styles (no style labels used), then add a NEW voice from 6 clips.
Questions: (1) does pre-training on other voices help the new voice? (2) can a style learned from OTHER
voices be applied to the new voice, which was only ever heard in one style?  Synthetic voices (proxy)."""
import json, os, shutil, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from voicelab import adapt, audio, data, infer, text, train

R = sys.argv[1] if len(sys.argv) > 1 else "/home/claude/run_ms"
OUT = sys.argv[2] if len(sys.argv) > 2 else None
SPK = {"s1": (0.80, 0.95), "s2": (1.00, 1.00), "s3": (1.25, 1.05), "s4": (1.50, 1.12), "s5": (0.90, 1.10), "s6": (1.15, 0.92)}
NEW = ("newbie", (1.35, 1.08))
CALM = dict(f0=1.0, formant=1.0, speed=1.0, gain=1.0, noise=0.003)
EXC = dict(f0=1.15, formant=1.02, speed=0.8, gain=1.3, noise=0.006)
def style_of(spk, st): return dict(f0=SPK_ALL[spk][0] * st["f0"], formant=SPK_ALL[spk][1] * st["formant"], speed=st["speed"], gain=st["gain"], noise=st["noise"])
SPK_ALL = dict(SPK, **{NEW[0]: NEW[1]})

def ckpt_step(path):
    return json.loads(bytes(np.load(path)["meta"]).decode())["step"] if os.path.exists(path) else 0

if not os.path.exists(f"{R}/base/manifest.jsonl"):
    shutil.rmtree(R, ignore_errors=True)
    k = 0
    for sp in SPK:
        for sn, st in (("calm", CALM), ("exc", EXC)):
            data.make_synthetic_corpus(f"{R}/base", 40, 100 + k, write_durs=True, style=style_of(sp, st), style_name=sn, prefix=f"{sp}{sn}_", append=k > 0, speaker=sp); k += 1
    data.prepare(f"{R}/base")
    for name, st, n, seed in (("adapt", CALM, 6, 900), ("held_calm", CALM, 20, 910), ("held_exc", EXC, 20, 920)):
        data.make_synthetic_corpus(f"{R}/{name}", n, seed, write_durs=True, style=style_of(NEW[0], st), style_name=name, speaker=NEW[0])
        shutil.copy(f"{R}/base/stats.npz", f"{R}/{name}/stats.npz"); data.prepare(f"{R}/{name}")
    # a held-out EXCITED clip of a base voice: the source of the 'excited' style for the new voice
    data.make_synthetic_corpus(f"{R}/ref_exc", 5, 777, write_durs=True, style=style_of("s2", EXC), style_name="exc", speaker="s2")
    shutil.copy(f"{R}/base/stats.npz", f"{R}/ref_exc/stats.npz"); data.prepare(f"{R}/ref_exc")
todo = 3000 - ckpt_step(f"{R}/ck_base/latest.npz")                      # resumable: safe to re-run after an interruption
if todo > 0:
    train.run(f"{R}/base", f"{R}/ck_base", todo, quiet=True, save_every=500, cfg=dict(style=True, n_spk="auto"))
todo = 1500 - ckpt_step(f"{R}/ck_scratch/latest.npz")
if todo > 0:
    train.run(f"{R}/adapt", f"{R}/ck_scratch", todo, bs=3, quiet=True, save_every=500, cfg=dict(style=True))   # same 6 clips, no pre-training

base, mean, std = infer.load_model(f"{R}/ck_base/latest.npz")
scr, _, _ = infer.load_model(f"{R}/ck_scratch/latest.npz")
adc, held_c, held_e, refe = (data.Corpus(f"{R}/{n}") for n in ("adapt", "held_calm", "held_exc", "ref_exc"))
s2 = json.load(open(f"{R}/base/speakers.json")).index("s2")
LR = lambda du: float(np.log(max(1.0, du[1:-1].mean())))

# --- the new voice, added with 6 calm clips: only its speaker row is trained
import copy
unadapted = copy.deepcopy(base); u_id = unadapted.add_speaker(); unadapted.spk_mean[u_id], unadapted.spk_rate[u_id] = adc.speaker_stats(1)[0][0], adc.speaker_stats(1)[1][0]
adapted = copy.deepcopy(base); a_id = adapt.adapt_speaker(adapted, adc, steps=300, lr=0.05, bs=3)

def ref_rel(model, items, ref_spk):          # style reference measured relative to its own speaker
    mel, du = items[2], items[1]
    return (mel[None] - model.spk_mean[ref_spk][None, None, :], np.ones((1, len(mel), 1)), np.array([LR(du) - model.spk_rate[ref_spk]]))

def evaluate(model, corpus, sid, ref_items, ref_spk, scratch=False):
    l1, le = [], []
    for tok, du, mel in corpus.items:
        t = tok[None]; tm = np.ones(t.shape)
        if scratch:
            ref = (ref_items[2][None], np.ones((1, len(ref_items[2]), 1)), np.array([LR(ref_items[1])]))
            l1.append(model.loss(t, tm, du[None], mel[None], ref=ref)[1])
            _, pd = model.infer(list(tok), ref_mel=ref_items[2], ref_frames_per_token=float(ref_items[1][1:-1].mean()))
        else:
            l1.append(model.loss(t, tm, du[None], mel[None], ref=ref_rel(model, ref_items, ref_spk), spk=np.array([sid]))[1])
            _, pd = model.infer(list(tok), ref_mel=ref_items[2], ref_frames_per_token=float(ref_items[1][1:-1].mean()), spk=sid, ref_spk=ref_spk)
        le.append(abs(pd.sum() - du.sum()) / du.sum())
    return np.mean(l1), 100 * np.mean(le)

calm_ref, exc_ref_new = adc.items[0], refe.items[0]
print("NEW voice (6 calm clips only).   mel L1 (true durations) | total-length error %")
print(f"{'':34s}{'calm test':>18s}{'excited test (never heard)':>32s}")
rows = [("1 scratch, same 6 clips", scr, 0, True, None), ("2 base model + mean voice (no adapt)", unadapted, u_id, False, None), ("3 base model + adapted voice", adapted, a_id, False, None)]
for name, m, sid, scratch, _ in rows:
    c = evaluate(m, held_c, sid, calm_ref, a_id if not scratch else 0, scratch)
    e = evaluate(m, held_e, sid, calm_ref if scratch else exc_ref_new, s2 if not scratch else 0, scratch)     # excited style: from ANOTHER voice (s2) when possible
    print(f"{name:34s}{c[0]:10.3f} | {c[1]:4.0f}%{e[0]:18.3f} | {e[1]:4.0f}%")
e2 = evaluate(adapted, held_e, a_id, calm_ref, a_id)         # same adapted voice, but WITHOUT the borrowed style (calm reference)
print(f"{'3b adapted voice, calm style only':34s}{'':18s}{e2[0]:18.3f} | {e2[1]:4.0f}%")

if OUT:                                                       # listening material
    os.makedirs(OUT, exist_ok=True)
    rng = np.random.default_rng(5); sent = "".join(rng.choice(data._LETTERS, 3)) + " " + "".join(rng.choice(data._LETTERS, 4)) + "।"
    base_d = [int(x) for x in rng.integers(4, 9, len(sent))]
    def truth(st):
        stt = dict(data.NEUTRAL, **style_of(NEW[0], st)); r2 = np.random.default_rng(7)
        durs = [5] + [max(2, int(round((b if c not in ' ।' else 4) * stt["speed"]))) for b, c in zip(base_d, sent)] + [5]
        w = np.concatenate([data._silence(5, r2, stt["noise"])] + [data.synth_char(c, d, r2, stt) for c, d in zip(sent, durs[1:-1])] + [data._silence(5, r2, stt["noise"])])
        return w
    tok = text.encode(sent)
    def say(model, sid, ref_items, ref_spk):
        mel, d = model.infer(tok, ref_mel=ref_items[2], ref_frames_per_token=float(ref_items[1][1:-1].mean()), spk=sid, ref_spk=ref_spk)
        return audio.griffin_lim(mel * std + mean, 60)
    audio.write_wav(f"{OUT}/1_truth_newvoice_calm.wav", truth(CALM))
    audio.write_wav(f"{OUT}/2_model_newvoice_calm.wav", say(adapted, a_id, calm_ref, a_id))
    audio.write_wav(f"{OUT}/3_truth_newvoice_excited.wav", truth(EXC))
    audio.write_wav(f"{OUT}/4_model_newvoice_excited_style_from_other_voice.wav", say(adapted, a_id, exc_ref_new, s2))
    audio.write_wav(f"{OUT}/5_model_newvoice_calm_style_only_for_comparison.wav", say(adapted, a_id, calm_ref, a_id))
    print("wrote audio to", OUT, "| sentence:", sent)
