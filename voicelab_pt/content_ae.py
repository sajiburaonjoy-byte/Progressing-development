"""PyTorch CPU Stage-1 Content-Style Disentangled Autoencoder (RVQ + GRL)."""
import torch
import torch.nn as nn
import torch.nn.functional as F


class _GradReverseFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, lambd):
        ctx.lambd = float(lambd)
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output):
        return -ctx.lambd * grad_output, None


def grad_reverse(x: torch.Tensor, lambd: float = 0.5) -> torch.Tensor:
    return _GradReverseFn.apply(x, lambd)


class VectorQuantizer(nn.Module):
    def __init__(self, codebook_size: int = 256, dim: int = 64, beta: float = 0.25):
        super().__init__()
        self.K = codebook_size
        self.D = dim
        self.beta = beta
        self.embedding = nn.Embedding(codebook_size, dim)
        nn.init.uniform_(self.embedding.weight, -1.0 / codebook_size, 1.0 / codebook_size)

    def forward(self, z: torch.Tensor):
        # z: (B, T, D)
        flat = z.reshape(-1, self.D)
        dist = (
            flat.pow(2).sum(dim=1, keepdim=True)
            + self.embedding.weight.pow(2).sum(dim=1).unsqueeze(0)
            - 2.0 * flat @ self.embedding.weight.t()
        )
        codes = dist.argmin(dim=1)
        q = self.embedding(codes).view_as(z)
        commit_loss = self.beta * F.mse_loss(z, q.detach()) + F.mse_loss(q, z.detach())
        q_st = z + (q - z).detach()  # straight-through estimator
        return q_st, codes.view(z.shape[0], z.shape[1]), commit_loss


class ResidualVQ(nn.Module):
    """2-level RVQ: Level 0 captures broad phonemes, Level 1 keeps consonant bursts."""
    def __init__(self, n_levels: int = 2, codebook_size: int = 256, dim: int = 64, beta: float = 0.25):
        super().__init__()
        self.levels = nn.ModuleList([VectorQuantizer(codebook_size, dim, beta) for _ in range(n_levels)])

    def forward(self, z: torch.Tensor):
        residual = z
        z_q = torch.zeros_like(z)
        total_loss = z.new_tensor(0.0)
        all_codes = []
        for vq in self.levels:
            q, codes, loss = vq(residual)
            z_q = z_q + q
            residual = residual - q.detach()
            total_loss = total_loss + loss
            all_codes.append(codes)
        return z_q, torch.stack(all_codes, dim=-1), total_loss


class ConvBlock(nn.Module):
    def __init__(self, channels: int, kernel: int = 5, dilation: int = 1, dropout: float = 0.1):
        super().__init__()
        pad = (kernel - 1) * dilation // 2
        self.net = nn.Sequential(
            nn.Conv1d(channels, channels, kernel, padding=pad, dilation=dilation),
            nn.GroupNorm(8, channels),
            nn.GELU(),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return x + self.net(x)


class ContentEncoder(nn.Module):
    """Maps CMVN log-mel (B, T, 80) -> speaker-neutral latent (B, T, D)."""
    def __init__(self, n_mels: int = 80, hidden: int = 192, z_dim: int = 64):
        super().__init__()
        self.inp = nn.Conv1d(n_mels, hidden, kernel_size=5, padding=2)
        self.blocks = nn.Sequential(
            ConvBlock(hidden, 5, dilation=1),
            ConvBlock(hidden, 5, dilation=2),
            ConvBlock(hidden, 5, dilation=1),
        )
        self.proj = nn.Conv1d(hidden, z_dim, kernel_size=1)

    def forward(self, cmvn_mel: torch.Tensor) -> torch.Tensor:
        x = cmvn_mel.transpose(1, 2)  # (B, n_mels, T)
        x = F.gelu(self.inp(x))
        x = self.blocks(x)
        return self.proj(x).transpose(1, 2)  # (B, T, z_dim)


class SpeakerEncoder(nn.Module):
    """Extracts a compact reference voice embedding from raw log-mel."""
    def __init__(self, n_mels: int = 80, hidden: int = 128, spk_dim: int = 64):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(n_mels, hidden, kernel_size=5, padding=2),
            nn.GELU(),
            nn.Conv1d(hidden, hidden, kernel_size=5, padding=2),
            nn.GELU(),
        )
        self.proj = nn.Linear(hidden * 2, spk_dim)

    def forward(self, ref_mel: torch.Tensor) -> torch.Tensor:
        x = self.conv(ref_mel.transpose(1, 2))  # (B, hidden, T)
        stats = torch.cat([x.mean(dim=-1), x.std(dim=-1, unbiased=False)], dim=-1)
        return F.normalize(self.proj(stats), p=2, dim=-1)


class MelDecoder(nn.Module):
    """Reconstructs target log-mel from content + reference speaker + F0/energy tone."""
    def __init__(self, z_dim: int = 64, spk_dim: int = 64, hidden: int = 192, n_mels: int = 80):
        super().__init__()
        self.inp = nn.Conv1d(z_dim + spk_dim + 2, hidden, kernel_size=5, padding=2)
        self.blocks = nn.Sequential(
            ConvBlock(hidden, 5, dilation=1),
            ConvBlock(hidden, 5, dilation=2),
            ConvBlock(hidden, 5, dilation=4),
        )
        self.out = nn.Conv1d(hidden, n_mels, kernel_size=1)

    def forward(self, z_q: torch.Tensor, spk_emb: torch.Tensor, f0_norm: torch.Tensor, en_norm: torch.Tensor):
        B, T, _ = z_q.shape
        spk_t = spk_emb.unsqueeze(1).expand(B, T, -1)
        cond = torch.cat([z_q, spk_t, f0_norm.unsqueeze(-1), en_norm.unsqueeze(-1)], dim=-1)
        x = F.gelu(self.inp(cond.transpose(1, 2)))
        x = self.blocks(x)
        return self.out(x).transpose(1, 2)  # (B, T, n_mels)


class ContentStyleAE(nn.Module):
    """Full Stage-1 audio-only disentanglement model (CPU friendly)."""
    def __init__(self, n_speakers: int = 8, n_mels: int = 80, hidden: int = 192,
                 z_dim: int = 64, spk_dim: int = 64, codebook_size: int = 256, n_levels: int = 2):
        super().__init__()
        self.content_enc = ContentEncoder(n_mels=n_mels, hidden=hidden, z_dim=z_dim)
        self.rvq = ResidualVQ(n_levels=n_levels, codebook_size=codebook_size, dim=z_dim)
        self.spk_enc = SpeakerEncoder(n_mels=n_mels, hidden=128, spk_dim=spk_dim)
        self.decoder = MelDecoder(z_dim=z_dim, spk_dim=spk_dim, hidden=hidden, n_mels=n_mels)
        # Adversarial speaker classifier on content latents (via GRL)
        self.adv_spk = nn.Sequential(
            nn.Linear(z_dim, 128),
            nn.GELU(),
            nn.Linear(128, n_speakers),
        )

    def forward(self, cmvn_mel: torch.Tensor, raw_mel: torch.Tensor,
                f0_norm: torch.Tensor, en_norm: torch.Tensor, grl_lambda: float = 0.5):
        z = self.content_enc(cmvn_mel)
        z_q, codes, vq_loss = self.rvq(z)
        spk_emb = self.spk_enc(raw_mel)
        pred_mel = self.decoder(z_q, spk_emb, f0_norm, en_norm)
        # Pool content over time and reverse gradient to erase speaker identity
        adv_logits = self.adv_spk(grad_reverse(z_q.mean(dim=1), grl_lambda))
        return pred_mel, codes, vq_loss, adv_logits, spk_emb

    @torch.no_grad()
    def convert(self, src_cmvn_mel: torch.Tensor, ref_raw_mel: torch.Tensor,
                f0_norm: torch.Tensor, en_norm: torch.Tensor) -> torch.Tensor:
        """Speak source words using reference speaker voice + given tone/energy."""
        z = self.content_enc(src_cmvn_mel)
        z_q, _, _ = self.rvq(z)
        ref_spk = self.spk_enc(ref_raw_mel)
        return self.decoder(z_q, ref_spk, f0_norm, en_norm)
