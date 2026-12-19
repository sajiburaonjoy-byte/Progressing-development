"""CPU-friendly Multi-Period Discriminator (MPD-lite) for de-metallic waveform training."""
import torch
import torch.nn as nn
import torch.nn.functional as F


class PeriodDisc(nn.Module):
    def __init__(self, period: int):
        super().__init__()
        self.period = period
        self.convs = nn.ModuleList([
            nn.Conv2d(1, 16, (5, 1), (3, 1), padding=(2, 0)),
            nn.Conv2d(16, 32, (5, 1), (3, 1), padding=(2, 0)),
            nn.Conv2d(32, 64, (5, 1), (3, 1), padding=(2, 0)),
        ])
        self.post = nn.Conv2d(64, 1, (3, 1), 1, padding=(1, 0))

    def forward(self, x: torch.Tensor):
        # x: (B, 1, L)
        fmap = []
        B, C, L = x.shape
        if L % self.period != 0:
            pad = self.period - (L % self.period)
            x = F.pad(x, (0, pad), mode="reflect")
            L = L + pad
        x = x.view(B, C, L // self.period, self.period)
        for conv in self.convs:
            x = F.leaky_relu(conv(x), 0.1)
            fmap.append(x)
        x = self.post(x)
        fmap.append(x)
        return x.flatten(1, -1), fmap


class MPDLite(nn.Module):
    def __init__(self, periods=(2, 3, 5, 7)):
        super().__init__()
        self.discs = nn.ModuleList([PeriodDisc(p) for p in periods])

    def forward(self, real: torch.Tensor, fake: torch.Tensor):
        r_outs, f_outs, r_fmaps, f_fmaps = [], [], [], []
        for d in self.discs:
            ro, rf = d(real)
            fo, ff = d(fake)
            r_outs.append(ro); f_outs.append(fo)
            r_fmaps.append(rf); f_fmaps.append(ff)
        return r_outs, f_outs, r_fmaps, f_fmaps


def discriminator_loss(r_outs, f_outs):
    loss = r_outs[0].new_tensor(0.0)
    for dr, df in zip(r_outs, f_outs):
        loss = loss + torch.mean((1.0 - dr) ** 2) + torch.mean(df ** 2)
    return loss / len(r_outs)


def generator_loss(f_outs):
    loss = f_outs[0].new_tensor(0.0)
    for df in f_outs:
        loss = loss + torch.mean((1.0 - df) ** 2)
    return loss / len(f_outs)


def feature_matching_loss(r_fmaps, f_fmaps):
    loss = r_fmaps[0][0].new_tensor(0.0)
    count = 0
    for rf_list, ff_list in zip(r_fmaps, f_fmaps):
        for rf, ff in zip(rf_list, ff_list):
            loss = loss + F.l1_loss(ff, rf.detach())
            count += 1
    return loss / max(1, count)
