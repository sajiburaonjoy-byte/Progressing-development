"""Own acoustic model: text -> (durations, log-mel). FastSpeech-style, tiny, CPU.

  tokens -> embedding -> conv encoder -> duration predictor
         -> length regulator (repeat by duration) + within-token position
         -> conv decoder -> mel
"""
import numpy as np
from . import nn
from .nn import param
from .text import VOCAB

DEFAULT_CFG = dict(d=96, n_enc=2, n_dec=3, k_enc=3, k_dec=5, n_mels=64, vocab=len(VOCAB), pos_dim=3,
                   style=False, d_style=16, d_ref=64, n_spk=0, tfeat_dim=0)


def regulate(durs, tmask):
    """durs (B,T) int frames per token -> idx (B,M), frame mask (B,M,1), pos feats (B,M,3)."""
    durs = (durs * tmask).astype(np.int64)
    B, T = durs.shape
    M = int(max(1, durs.sum(1).max()))
    idx = np.zeros((B, M), np.int64)
    fm = np.zeros((B, M, 1))
    pos = np.zeros((B, M, 3))
    for b in range(B):
        d = durs[b]
        n = int(d.sum())
        if n == 0:
            continue
        idx[b, :n] = np.repeat(np.arange(T), d)
        fm[b, :n, 0] = 1
        starts = np.concatenate([[0], np.cumsum(d)[:-1]])
        within = np.arange(n) - np.repeat(starts, d)
        dd = np.repeat(d, d).astype(float)
        pos[b, :n, 0] = within / dd
        pos[b, :n, 1] = 1.0 / dd
        pos[b, :n, 2] = np.log(dd) / 3.0
    return idx, fm, pos


class VoiceModel:
    """text -> (durations, log-mel), optionally conditioned on
         * speaker  (cfg.n_spk > 0):  learned voice identity vector, one row per speaker
         * style    (cfg.style):      global tone/energy/register/speed taken from a reference clip, measured
                                      RELATIVE to that clip's speaker (so a style learned from other voices can
                                      be applied to a new voice)
         * text features (cfg.tfeat_dim > 0): per-token vectors from an external NLP component (nlp_hook.py)
    """

    def __init__(self, cfg=None, seed=0):
        self.cfg = dict(DEFAULT_CFG, **(cfg or {}))
        c, rng = self.cfg, np.random.default_rng(seed)
        self.p = {}
        d = c["d"]

        def lin(n, i, o):
            lim = np.sqrt(6.0 / (i + o))
            self.p[n + ".W"] = param(rng.uniform(-lim, lim, (i, o)))
            self.p[n + ".b"] = param(np.zeros(o))

        def conv(n, k, i, o):
            lim = np.sqrt(6.0 / (k * i + o))
            self.p[n + ".W"] = param(rng.uniform(-lim, lim, (k, i, o)))
            self.p[n + ".b"] = param(np.zeros(o))

        def ln(n, dim):
            self.p[n + ".g"] = param(np.ones(dim))
            self.p[n + ".be"] = param(np.zeros(dim))

        self.p["emb"] = param(rng.normal(0, 0.3, (c["vocab"], d)))
        for i in range(c["n_enc"]):
            ln(f"enc{i}.ln", d); conv(f"enc{i}.conv", c["k_enc"], d, d); lin(f"enc{i}.out", d, d)
        ln("dur.ln", d); conv("dur.conv", 3, d, d); lin("dur.out", d, 1)
        lin("pos", c["pos_dim"], d)
        for i in range(c["n_dec"]):
            ln(f"dec{i}.ln", d); conv(f"dec{i}.conv", c["k_dec"], d, d); lin(f"dec{i}.out", d, d)
        ln("final.ln", d); lin("final.out", d, c["n_mels"])
        lin("proto", d, c["n_mels"])        # per-token mean-mel prototype (for alignment)
        if c["style"]:                      # reference/style encoder
            conv("sty.c1", 5, c["n_mels"], c["d_ref"]); conv("sty.c2", 5, c["d_ref"], c["d_ref"])
            lin("sty.out", c["d_ref"] + 1, c["d_style"])
            lin("sty.enc", c["d_style"], d); lin("sty.dec", c["d_style"], d)
        if c["n_spk"]:
            self.p["spk.emb"] = param(rng.normal(0, 0.3, (c["n_spk"], d)))
            lin("spk.enc", d, d); lin("spk.dec", d, d)
        if c["tfeat_dim"]:
            lin("tf.proj", c["tfeat_dim"], d)
        k = max(1, c["n_spk"])
        self.spk_mean = np.zeros((k, c["n_mels"]), np.float32)   # long-term mean (normalised) mel per speaker
        self.spk_rate = np.zeros(k, np.float32)                  # mean log(frames per token) per speaker

    # -- helpers -------------------------------------------------------
    def _ln(self, x, n): return nn.layernorm(x, self.p[n + ".g"], self.p[n + ".be"])
    def _lin(self, x, n): return nn.linear(x, self.p[n + ".W"], self.p[n + ".b"])
    def _conv(self, x, n): return nn.conv1d(x, self.p[n + ".W"], self.p[n + ".b"])

    def encode(self, tokens, tmask, tfeat=None):
        m = tmask[..., None]
        e = nn.embedding(tokens, self.p["emb"])
        if tfeat is not None and self.cfg["tfeat_dim"]:
            e = nn.add(e, self._lin(nn.Tensor(tfeat), "tf.proj"))
        h = nn.mul_const(e, m)
        for i in range(self.cfg["n_enc"]):
            y = nn.relu(self._conv(self._ln(h, f"enc{i}.ln"), f"enc{i}.conv"))
            h = nn.add(h, nn.mul_const(self._lin(y, f"enc{i}.out"), m))
        return h

    def predict_logdur(self, h):
        y = nn.relu(self._conv(self._ln(h, "dur.ln"), "dur.conv"))
        return nn.squeeze_last(self._lin(y, "dur.out"))

    def predict_proto(self, h):
        return self._lin(h, "proto")

    def style_vec(self, ref_mel, ref_mask, log_rate):
        """ref_mel (B,M,n_mels) normalised (speaker-relative if n_spk), ref_mask (B,M,1), log_rate (B,)."""
        x = nn.relu(self._conv(nn.Tensor(ref_mel), "sty.c1"))
        x = nn.relu(self._conv(x, "sty.c2"))
        z = nn.concat_const(nn.masked_mean_time(x, ref_mask), np.asarray(log_rate)[:, None])
        return nn.tanh(self._lin(z, "sty.out"))

    def spk_vec(self, spk):
        return nn.embedding(np.asarray(spk, np.int64), self.p["spk.emb"])

    def decode(self, h, idx, fm, pos, sv=None, sp=None):
        x = nn.gather_rows(h, idx)
        if sv is not None:
            x = nn.add_seq_vec(x, self._lin(sv, "sty.dec"))
        if sp is not None:
            x = nn.add_seq_vec(x, self._lin(sp, "spk.dec"))
        x = nn.add(x, self._lin(nn.Tensor(pos), "pos"))
        x = nn.mul_const(x, fm)
        for i in range(self.cfg["n_dec"]):
            y = nn.relu(self._conv(self._ln(x, f"dec{i}.ln"), f"dec{i}.conv"))
            x = nn.add(x, nn.mul_const(self._lin(y, f"dec{i}.out"), fm))
        return self._lin(self._ln(x, "final.ln"), "final.out")

    # -- training / inference -------------------------------------------
    def loss(self, tokens, tmask, durs, mel, dur_weight=0.1, proto_weight=0.5, ref=None, spk=None, tfeat=None):
        """mel is (B,M,n_mels) normalised; M must equal durs.sum(1).max() (padded).
        Style reference = the utterance's own mel (minus its speaker's mean) unless ref=(mel,mask,log_rate)."""
        h = self.encode(tokens, tmask, tfeat)
        idx, fm, pos = regulate(durs, tmask)
        sv = sp = None
        if self.cfg["n_spk"]:
            sp = self.spk_vec(spk)
            h = nn.add_seq_vec(h, self._lin(sp, "spk.enc"))
        if self.cfg["style"]:
            if ref is None:
                n_tok = np.maximum(tmask.sum(1), 1.0)
                lr = np.log(np.maximum((durs * tmask).sum(1) / n_tok, 1.0))
                rm = mel[:, :idx.shape[1]]
                if self.cfg["n_spk"]:
                    rm = rm - self.spk_mean[spk][:, None, :]; lr = lr - self.spk_rate[spk]
                sv = self.style_vec(rm, fm, lr)
            else:
                sv = self.style_vec(*ref)
            h = nn.add_seq_vec(h, self._lin(sv, "sty.enc"))
        ld = self.predict_logdur(h)
        pred = self.decode(h, idx, fm, pos, sv, sp)
        l_mel = nn.masked_l1(pred, mel[:, :idx.shape[1]], fm)
        l_dur = nn.masked_mse(ld, np.log(np.maximum(durs, 1)), tmask)
        l_proto = nn.masked_l1(nn.gather_rows(self.predict_proto(h), idx), mel[:, :idx.shape[1]], fm)
        total = nn.scalar_add(nn.scalar_add(l_mel, l_dur, dur_weight), l_proto, proto_weight)
        return total, float(l_mel.data), float(l_dur.data), float(l_proto.data)

    def infer(self, tokens, speed=1.0, ref_mel=None, ref_frames_per_token=None, spk=None, ref_spk=None, tfeat=None):
        """tokens: list[int] -> normalised mel (M, n_mels), durations.
        spk: voice to speak with.  ref_mel (+ its frames-per-token, + ref_spk = whose voice the reference is)
        gives the STYLE; it is measured relative to its own speaker, then applied to `spk`."""
        with nn.no_grad():
            t = np.asarray(tokens, np.int64)[None, :]
            tm = np.ones(t.shape)
            h = self.encode(t, tm, None if tfeat is None else np.asarray(tfeat, np.float32)[None])
            sv = sp = None
            if self.cfg["n_spk"]:
                sp = self.spk_vec([0 if spk is None else spk])
                h = nn.add_seq_vec(h, self._lin(sp, "spk.enc"))
            if self.cfg["style"]:
                if ref_mel is None:
                    raise ValueError("this model is style-conditioned: pass ref_mel")
                r = np.asarray(ref_mel, np.float32)[None]
                lr = np.log(max(1.0, ref_frames_per_token or 6.0)) * np.ones(1)
                if self.cfg["n_spk"]:
                    rs = 0 if ref_spk is None else ref_spk
                    r = r - self.spk_mean[rs][None, None, :]; lr = lr - self.spk_rate[rs]
                sv = self.style_vec(r, np.ones((1, r.shape[1], 1)), lr)
                h = nn.add_seq_vec(h, self._lin(sv, "sty.enc"))
            d = np.exp(self.predict_logdur(h).data) / speed
            d = np.maximum(1, np.rint(d)).astype(np.int64)
            idx, fm, pos = regulate(d, tm)
            return self.decode(h, idx, fm, pos, sv, sp).data[0], d[0]

    def add_speaker(self):
        """Append a new voice (initialised at the mean of the known voices). Returns its id."""
        E = self.p["spk.emb"]
        E.data = np.concatenate([E.data, E.data.mean(0, keepdims=True)], 0)
        self.spk_mean = np.concatenate([self.spk_mean, self.spk_mean.mean(0, keepdims=True)], 0)
        self.spk_rate = np.concatenate([self.spk_rate, [self.spk_rate.mean()]]).astype(np.float32)
        self.cfg["n_spk"] += 1
        return self.cfg["n_spk"] - 1

    def n_params(self):
        return int(sum(p.data.size for p in self.p.values()))
