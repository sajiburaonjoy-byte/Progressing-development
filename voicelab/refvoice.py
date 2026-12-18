"""Speak learned content in a reference voice using that voice's REAL waveform (unit selection + TD-PSOLA).

Why: a vocoder fed a decoded mel invents the waveform, and the decoded mel still carries the training speaker's
formant movement. Adding the reference's average envelope to it gives a hybrid of both voices. Here the output is cut
only from the reference recording, so no other voice can be heard. The content (which sound, when) comes from the
model's speaker-neutral mel; the melody (F0) comes from an explicit contour; the timbre, breath and micro-detail are
the reference speaker's own recorded samples (the same carrier idea as the V6 experiment, with a time map added)."""
import numpy as np
from scipy.ndimage import gaussian_filter1d, uniform_filter1d
from scipy.signal import butter, sosfiltfilt

from . import audio, pitch, psola, vocoder, musicguard

MIN_SECONDS = 20.0
_HIGHPASS = butter(4, 75.0, "highpass", fs=audio.SR, output="sos")


def _activity(lm):
    lvl = lm.mean(1)
    lo, hi = np.percentile(lvl, 10), np.percentile(lvl, 95)
    act = uniform_filter1d((lvl > lo + 0.25 * (hi - lo)).astype(np.float32), 9) > 0.5
    return act, float(np.median(lvl[act])) if act.any() else float(np.median(lvl))


def reference_envelope(lm):
    """Stationary envelope + level of a recording (same definition as the training data's per-file normalisation)."""
    act, off = _activity(lm)
    base = np.median(lm[act], axis=0) if act.any() else np.median(lm, axis=0)
    return (base + off).astype(np.float32)


def _mel_centres(n_mels):
    return audio._m2h(np.linspace(audio._h2m(audio.FMIN), audio._h2m(audio.FMAX), n_mels + 2))[1:-1]


def warp_matrix(n_mels, alpha):
    """Frequency warp on the mel axis: content at frequency f moves to f * alpha (alpha > 1 = shorter vocal tract)."""
    hz = _mel_centres(n_mels)
    pos = np.interp(hz / alpha, hz, np.arange(n_mels))
    lo = np.clip(np.floor(pos).astype(int), 0, n_mels - 2)
    frac = np.clip(pos - lo, 0.0, 1.0)
    W = np.zeros((n_mels, n_mels))
    W[np.arange(n_mels), lo] = 1.0 - frac
    W[np.arange(n_mels), lo + 1] += frac
    return W


def warp_log_mel(x, alpha):
    x = np.asarray(x, np.float64)
    return x @ warp_matrix(x.shape[-1], alpha).T


def warp_from_pitch(reference_f0, source_f0, exponent=0.35, lo=0.85, hi=1.25):
    """Vocal-tract factor from the two speakers' median pitch (formants move with pitch across speakers roughly as
    ratio**0.35: male 148 Hz -> female 232 Hz gives about 1.17). A long-term-spectrum estimate was tried and rejected:
    it follows the microphone's colour, not the vocal tract (it gave 1.16 for a male reference and 1.04 for a female one)."""
    return float(np.clip((float(reference_f0) / max(float(source_f0), 1.0)) ** exponent, lo, hi))


def descriptor(x, keep=28, sigma=0.4):
    """Speaker-neutral content descriptor: standardised mel, cepstrally smoothed along frequency (no harmonic ripple)
    and lightly smoothed in time."""
    x = vocoder.smooth_envelope(np.asarray(x, np.float64), keep)
    return gaussian_filter1d(x, sigma, axis=0, mode="nearest") if sigma > 0 else x


class ReferenceVoice:
    def __init__(self, y, mean, std, envelope=None, step=audio.HOP / audio.SR):
        y = np.asarray(y, np.float64).reshape(-1)
        if len(y) < int(2 * audio.SR):
            raise ValueError("reference voice must contain at least two seconds of audio")
        self.y = y
        self.seconds = len(y) / audio.SR
        self.mean = np.asarray(mean, np.float64)
        self.std = np.asarray(std, np.float64)
        lm = audio.log_mel(y)
        self.envelope = np.asarray(envelope if envelope is not None else reference_envelope(lm), np.float64)
        self.frames = len(lm)
        self.desc = descriptor((lm - self.envelope[None, :] - self.mean) / self.std)
        f0, voicing = vocoder.frame_prosody(y, self.frames)
        self.f0 = f0
        self.voiced = voicing > 0.5
        voiced_f0 = f0[f0 > 0]
        self.median_f0 = float(np.median(voiced_f0)) if len(voiced_f0) else 130.0
        t, f, _ = pitch.track_f0(y, audio.SR, step=0.01)
        self.marks, self.periods, self.mark_voiced = psola.pitch_marks(y, audio.SR, t, f)
        self.level = lm.mean(1)
        step = np.sqrt(((self.desc[1:] - self.desc[:-1]) ** 2).mean(1))
        self.join_norm = float(3.0 * np.median(step)) + 1e-6
        self.bad = musicguard.music_frame_mask(y, self.frames)
        keep_marks = ~self.bad[np.minimum(self.marks // audio.HOP, self.frames - 1)]
        if keep_marks.sum() > 0.5 * len(self.marks) and not keep_marks.all():
            self.marks, self.periods, self.mark_voiced = self.marks[keep_marks], self.periods[keep_marks], self.mark_voiced[keep_marks]
        self.lm = lm
        self.tilt_passes = 2

    def coverage_warning(self):
        if self.seconds < MIN_SECONDS:
            return ("reference voice is only %.0f s; unit selection needs about 60-120 s to cover the sounds" % self.seconds)
        return None

    def select(self, content, voicing, jump_cost=8.0, stay_cost=4.0, candidates=10, join="spectral"):
        """Unit selection: for each target frame choose a reference frame (Viterbi over target cost + join cost).

        content: standardised, speaker-neutral mel (frames x n_mels) from the model. voicing: per-frame voiced flag."""
        T = descriptor(content)
        n = len(T)
        d2 = (np.sum(T ** 2, 1)[:, None] + np.sum(self.desc ** 2, 1)[None, :] - 2.0 * T @ self.desc.T)
        d2 = np.maximum(d2, 0.0) / T.shape[1]
        d2[:, self.bad] += 1e3
        if voicing is not None:
            voiced_t = np.asarray(voicing, np.float64)[:n] > 0.5
            voiced_t = np.pad(voiced_t, (0, n - len(voiced_t)))
            mismatch = voiced_t[:, None] != self.voiced[None, :]
            d2 = d2 + mismatch * (np.median(d2) * 6.0 + 1.0)
        m = d2.shape[1]
        k0 = int(min(candidates, m))
        top = np.argpartition(d2, k0 - 1, axis=1)[:, :k0]
        width = 2 * k0
        cand = np.zeros((n, width), int)
        for i in range(n):
            pool = top[i]
            if i > 0:
                pool = np.concatenate([pool, np.minimum(cand[i - 1] + 1, m - 1)])
            pool = np.unique(pool)
            if len(pool) > width:
                pool = pool[np.argsort(d2[i, pool])[:width]]
            cand[i, :len(pool)] = pool
            cand[i, len(pool):] = pool[-1]
        k = width
        local = np.take_along_axis(d2, cand, 1)
        scale = float(np.median(local.min(1))) + 1e-6
        cost = local[0].copy()
        back = np.zeros((n, k), int)
        for i in range(1, n):
            prev, cur = cand[i - 1], cand[i]
            delta = cur[None, :] - prev[:, None]
            if join == "spectral":
                nxt = np.minimum(prev + 1, m - 1)
                gap = np.sqrt(((self.desc[nxt][:, None, :] - self.desc[cur][None, :, :]) ** 2).mean(2))
                shape = np.clip(gap / self.join_norm, 0.2, 1.0)
                trans = np.where(delta == 1, 0.0, np.where(delta == 0, stay_cost * scale, jump_cost * scale * shape))
            else:
                trans = np.where(delta == 1, 0.0, np.where(delta == 0, stay_cost * scale, jump_cost * scale))
            tot = cost[:, None] + trans
            back[i] = np.argmin(tot, 0)
            cost = tot[back[i], np.arange(k)] + local[i]
        path = np.zeros(n, int)
        j = int(np.argmin(cost))
        for i in range(n - 1, -1, -1):
            path[i] = cand[i, j]
            j = back[i, j]
        return path, float(np.mean(np.take_along_axis(d2, path[:, None], 1)))

    def render(self, content, f0, voicing):
        """Waveform of length HOP*(frames-1): reference samples, content from `content`, pitch from `f0` (Hz, 0 = unvoiced).

        voicing=None lets the chosen reference frames decide which frames are voiced."""
        n = len(content)
        f0 = np.asarray(f0, np.float64)[:n]
        if voicing is not None:
            voicing = np.asarray(voicing, np.float64)[:n]
        path, dist = self.select(content, voicing)
        if voicing is None:
            # voicing not known (text model): a frame is voiced when the reference frame chosen for it is voiced.
            voicing = self.voiced[path].astype(np.float64)
            f0 = np.where(voicing > 0.5, np.where(f0 > 0, f0, self.median_f0), 0.0)
        f0f = pitch.fill_unvoiced(np.pad(f0, (0, n - len(f0))), self.median_f0)
        hop = audio.HOP

        def frame_of(t):
            return int(min(n - 1, max(0, round(t * audio.SR / hop))))

        def time_map(t):
            i = frame_of(t)
            return (path[i] * hop + (t * audio.SR - i * hop)) / audio.SR

        def voiced_fn(t):
            i = frame_of(t)
            return voicing[i] > 0.5 and f0[i] > 0

        out = psola.resynthesize(self.y, audio.SR, self.marks, self.periods, self.mark_voiced,
                                 lambda t: f0f[frame_of(t)], voiced_fn, time_map=time_map, n_out=hop * (n - 1))
        self.last_selection_distance = dist
        # PSOLA overlap-add of cycles adds sub-100 Hz energy that the recording never had; remove it.
        out = sosfiltfilt(_HIGHPASS, out)
        # Cycle overlap-add also tilts the broad spectrum. Pull the smooth envelope back to that of the REAL reference
        # frames that were selected (a gentle, clipped, harmonic-preserving correction; nothing is invented).
        target = self.lm[path]
        for _ in range(self.tilt_passes):
            out = vocoder._shape_correction(out, target, keep=18, limit=1.5)
        return out

    def warp_content(self, content, alpha):
        """Move a speaker-neutral content descriptor (standardised mel) to this voice's vocal-tract scale."""
        neutral = np.asarray(content, np.float64) * self.std + self.mean
        return (warp_log_mel(neutral, alpha) - self.mean) / self.std

    def contour_from_source(self, source_f0, gravity=0.30, gain=0.9):
        """V6 rule: the source's melody in semitones from ITS tonic, applied around this voice's register."""
        st, tonic = vocoder.semitone_contour(source_f0)
        base = 2.0 ** ((1.0 - gravity) * np.log2(self.median_f0) + gravity * np.log2(tonic))
        return vocoder.contour_to_f0(st, base, gain=gain)
