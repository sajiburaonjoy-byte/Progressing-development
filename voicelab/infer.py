"""text -> wav.   python -m voicelab.infer --ckpt CKPT --text "..." --out out.wav"""
import argparse
import json
import numpy as np
from . import audio, master as _master, text, vocoder, refvoice, provenance
from .model import VoiceModel


def load_model(ckpt):
    z = np.load(ckpt)
    meta = json.loads(bytes(z["meta"]).decode())
    m = VoiceModel(meta["cfg"])
    for k in m.p:
        m.p[k].data = z["p/" + k].astype(m.p[k].data.dtype)
    return m, np.array(meta["mel_mean"], np.float32), np.array(meta["mel_std"], np.float32)


def synthesize(model, mean, std, s, speed=1.0, loudness_master=True, pitch_wav=None, base_hz=None, contour_gain=0.9, passes=2, reference_voice=None, **infer_kw):
    """text -> wav. Phase-locked harmonic+noise vocoder (no Griffin-Lim), then loudness normalisation + true-peak limiter.

    pitch_wav: optional waveform whose tonic-relative melody (semitones from its own median F0) is applied around base_hz
    (default: that waveform's own register). Without it a gentle falling contour at base_hz (default 130 Hz) is used.
    reference_voice: a refvoice.ReferenceVoice. The speech is then cut from that voice's real recording (no vocoder)."""
    mel, durs = model.infer(text.encode(s), speed, **infer_kw)
    lm = audio.smooth_log_mel(mel * std + mean, sigma=0.55)
    n = len(lm)
    voicing = vocoder.voicing_from_mel(lm)
    pf0 = None
    if pitch_wav is not None:
        rf0, rv = vocoder.frame_prosody(pitch_wav)
        if (rf0 > 0).sum() >= 10:
            f0s, _ = vocoder.stretch_prosody(rf0, rv, n)
            st, tonic = vocoder.semitone_contour(rf0)
            st_s, _ = vocoder.stretch_prosody(np.where(np.isnan(st), 0.0, st) + 100.0, rv, n)
            st_s = np.where(f0s > 0, st_s - 100.0, np.nan)
            pf0 = vocoder.contour_to_f0(st_s, base_hz or tonic, gain=contour_gain)
    if pf0 is None:
        base = base_hz or 130.0
        pf0 = base * 2.0 ** (-2.0 * np.linspace(0.0, 1.0, n) / 12.0)
    if reference_voice is not None:
        # The reference recording decides which frames are voiced; only the melody is supplied.
        wav = reference_voice.render(mel, np.where(np.isnan(pf0), 0.0, pf0), None)
    else:
        pf0 = np.where(voicing > 0.5, np.where(pf0 > 0, pf0, np.median(pf0[pf0 > 0]) if (pf0 > 0).any() else 130.0), 0.0)
        wav = vocoder.render(lm, pf0, voicing, passes=passes)
    if loudness_master:
        wav, _ = _master.master(wav, -18.0, -1.0)
    return wav, lm, durs


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True); ap.add_argument("--text", required=True)
    ap.add_argument("--out", default="out.wav"); ap.add_argument("--speed", type=float, default=1.0)
    ap.add_argument("--style-ref", help="reference WAV: only its speaker-neutral speaking style/tone is used")
    ap.add_argument("--ref-frames-per-token", type=float, default=6.0)
    ap.add_argument("--reference-voice", help="WAV (about 1-2 min) of the voice to speak in; its real samples are used, no vocoder")
    a = ap.parse_args()
    m, mean, std = load_model(a.ckpt)
    kw = {}
    if m.cfg["style"]:
        if not a.style_ref:
            ap.error("this model learns style only; supply --style-ref (speaker identity is not supported)")
        ref_wav = audio.read_wav(a.style_ref)
        ref = audio.log_mel(ref_wav)
        kw = dict(ref_mel=(ref - mean) / std, ref_frames_per_token=a.ref_frames_per_token)
    rv = None
    if a.reference_voice:
        rv = refvoice.ReferenceVoice(audio.read_wav(a.reference_voice), mean, std)
        if rv.coverage_warning():
            print("WARNING:", rv.coverage_warning())
    wav, _, _ = synthesize(m, mean, std, a.text, a.speed, pitch_wav=(ref_wav if m.cfg["style"] else None),
                           base_hz=(rv.median_f0 if rv is not None else None), reference_voice=rv, **kw)
    audio.write_wav(a.out, wav)
    provenance.stamp(a.out, reference=a.reference_voice, extra={"text": a.text})
    print("wrote", a.out)
    print(provenance.NOTICE)
