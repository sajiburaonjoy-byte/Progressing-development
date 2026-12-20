import torch
import torch.nn as nn
import torch.nn.functional as F

from .units import CONTENT_DIM, STYLE_DIM_IN


class GradRev(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, lam):
        ctx.lam = lam
        return x.view_as(x)

    @staticmethod
    def backward(ctx, g):
        return -ctx.lam * g, None


class StyleEncoder(nn.Module):
    def __init__(self, in_dim=STYLE_DIM_IN, hid=48, out=16):
        super().__init__()
        self.c1 = nn.Conv1d(in_dim, hid, 3, padding=1)
        self.c2 = nn.Conv1d(hid, hid, 3, padding=1)
        self.out = nn.Linear(hid * 2, out)

    def forward(self, x, mask):
        h = F.gelu(self.c1(x.transpose(1, 2)))
        h = F.gelu(self.c2(h)).transpose(1, 2)
        m = mask.unsqueeze(-1).float()
        cnt = m.sum(1).clamp(min=1)
        mean = (h * m).sum(1) / cnt
        var = (((h - mean.unsqueeze(1)) ** 2) * m).sum(1) / cnt
        return self.out(torch.cat([mean, (var + 1e-5).sqrt()], -1))


class Interpreter(nn.Module):
    def __init__(self, d=64, style_dim=16, n_layers=3, n_spk=0):
        super().__init__()
        self.cfg = dict(d=d, style_dim=style_dim, n_layers=n_layers, n_spk=n_spk)
        self.style = StyleEncoder(out=style_dim)
        self.inp = nn.Linear(CONTENT_DIM, d)
        self.local = nn.Conv1d(d, d, 5, padding=2)
        self.films = nn.ModuleList([nn.Linear(style_dim, 2 * d) for _ in range(n_layers)])
        self.layers = nn.ModuleList([
            nn.TransformerEncoderLayer(d, 4, 2 * d, dropout=0.1, batch_first=True, norm_first=True)
            for _ in range(n_layers)
        ])
        self.norm = nn.LayerNorm(d)
        self.head = nn.Linear(d, 6)
        self.adv = nn.Sequential(nn.Linear(style_dim, 32), nn.GELU(), nn.Linear(32, max(n_spk, 1)))

    def encode_style(self, style, smask):
        return self.style(style, smask)

    def forward(self, content, mask, style, smask, s=None, adv_lambda=0.0):
        if s is None:
            s = self.style(style, smask)
        h = self.inp(content)
        h = h + F.gelu(self.local(h.transpose(1, 2))).transpose(1, 2)
        for film, layer in zip(self.films, self.layers):
            g, b = film(s).chunk(2, dim=-1)
            h = h * (1 + g.unsqueeze(1)) + b.unsqueeze(1)
            h = layer(h, src_key_padding_mask=~mask)
        o = self.head(self.norm(h))
        out = dict(length=o[..., 0], pause_len=o[..., 1], pause_logit=o[..., 2],
                   pitch=o[..., 3], slope=o[..., 4], energy=o[..., 5], style=s)
        if self.cfg["n_spk"] > 0:
            out["adv"] = self.adv(GradRev.apply(s, adv_lambda))
        return out


def _masked(x, m):
    m = m.float()
    return (x * m).sum() / m.sum().clamp(min=1.0)


def loss_fn(out, batch, adv_lambda=0.0):
    t = {k: torch.as_tensor(v) for k, v in batch.items()}
    m = t["mask"]
    pm = m.clone()
    last = m.sum(1) - 1
    pm[torch.arange(len(last)), last] = False
    vm = m & (t["voiced"] > 0)
    h = lambda a, b: F.smooth_l1_loss(a, b, reduction="none")
    parts = dict(
        length=_masked(h(out["length"], t["length"]), m),
        pause=_masked(F.binary_cross_entropy_with_logits(out["pause_logit"], t["has_pause"], reduction="none"), pm),
        pause_len=_masked(h(out["pause_len"], t["pause_len"]), pm & (t["has_pause"] > 0)),
        pitch=_masked(h(out["pitch"], t["pitch"]), vm),
        slope=_masked(h(out["slope"], t["slope"]), vm),
        energy=_masked(h(out["energy"], t["energy"]), m),
    )
    total = sum(parts.values())
    if "adv" in out and adv_lambda > 0:
        adv = F.cross_entropy(out["adv"], t["spk"])
        parts["adv"] = adv
        total = total + adv
    return total, parts
