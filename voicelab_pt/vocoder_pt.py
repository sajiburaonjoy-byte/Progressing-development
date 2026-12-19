"""PyTorch CPU-friendly NSF-Lite Neural Waveform Generator v2 (anti-metallic, wider filter)."""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

SR = 16000
HOP = 256


class HarmonicSource(nn.Module):
    """Generates smooth, phase-locked harmonic + noise excitation from smoothed F0."""
    def __init__(self, n_harmonics: int = 16, sr: int = SR, hop: int = HOP, noise_std: float = 0.002):
        super().__init__()
        self.n_harmonics = n_harmonics
        self.sr = sr
        self.hop = hop
        self.noise_std = noise_std
        # Learnable harmonic roll-off weights to reduce tubular/metallic buzz
        init_w = torch.tensor([1.0 / (k ** 0.75) for k in range(1, n_harmonics + 1)], dtype=torch.float32)
        self.harm_weights = nn.Parameter(init_w)
        # Fixed gentle initial phase offsets to avoid spiky impulse peaks
        init_phi = torch.linspace(0.0, math.pi, n_harmonics)
        self.register_buffer("phi0", init_phi)

    def forward(self, f0_hz: torch.Tensor) -> torch.Tensor:
        # f0_hz: (B, T) in Hz (0 for unvoiced)
        B, T = f0_hz.shape
        n_samples = T * self.hop
        f0_up = F.interpolate(f0_hz.unsqueeze(1), size=n_samples, mode="linear", align_corners=False).squeeze(1)
        # Smooth voiced gate prevents sharp buzz clicks on/off
        voiced = torch.sigmoid((f0_up - 45.0) * 0.25)

        mult = torch.arange(1, self.n_harmonics + 1, device=f0_hz.device, dtype=f0_hz.dtype).view(1, 1, -1)
        inst_freq = f0_up.unsqueeze(-1) * mult
        nyq_mask = (inst_freq < (self.sr * 0.46)).float()
        phase = torch.cumsum(inst_freq / self.sr, dim=1) * (2.0 * math.pi) + self.phi0.view(1, 1, -1)
        w = F.softplus(self.harm_weights).view(1, 1, -1)
        w = w / (w.sum() + 1e-6)
        harm = (torch.sin(phase) * nyq_mask * w).sum(dim=-1, keepdim=True) * voiced.unsqueeze(-1) * 0.35

        noise_amp = voiced * self.noise_std + (1.0 - voiced) * 0.035
        noise = torch.randn(B, n_samples, 1, device=f0_hz.device, dtype=f0_hz.dtype) * noise_amp.unsqueeze(-1)
        return (harm + noise).transpose(1, 2)  # (B, 1, L)


class ResBlock1D(nn.Module):
    def __init__(self, ch: int, k: int = 5, dilations=(1, 3, 5)):
        super().__init__()
        self.layers = nn.ModuleList([
            nn.Sequential(
                nn.LeakyReLU(0.1),
                nn.Conv1d(ch, ch, k, padding=(k - 1) * d // 2, dilation=d),
                nn.LeakyReLU(0.1),
                nn.Conv1d(ch, ch, k, padding=(k - 1) // 2),
            )
            for d in dilations
        ])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            x = x + layer(x)
        return x


class NeuralVocoderPT(nn.Module):
    """Wider NSF-Lite neural vocoder v2: 256->128->64->32 ch filter kills hollow/pipe tone."""
    def __init__(self, n_mels: int = 80, channels: int = 256, hop: int = HOP):
        super().__init__()
        self.hop = hop
        self.source = HarmonicSource(n_harmonics=16, sr=SR, hop=hop)
        self.mel_pre = nn.Conv1d(n_mels, channels, kernel_size=5, padding=2)
        self.up1 = nn.ConvTranspose1d(channels, channels // 2, kernel_size=16, stride=8, padding=4)
        self.up2 = nn.ConvTranspose1d(channels // 2, channels // 4, kernel_size=16, stride=8, padding=4)
        self.up3 = nn.ConvTranspose1d(channels // 4, channels // 8, kernel_size=8, stride=4, padding=2)
        c_out = channels // 8  # 32 channels (double v1)
        self.src_proj = nn.Conv1d(1, c_out, kernel_size=7, padding=3)
        self.res1 = ResBlock1D(c_out, k=5, dilations=(1, 3, 5))
        self.res2 = ResBlock1D(c_out, k=7, dilations=(1, 3, 5))
        self.post = nn.Conv1d(c_out, 1, kernel_size=7, padding=3)

    def forward(self, logmel: torch.Tensor, f0_hz: torch.Tensor) -> torch.Tensor:
        x = F.leaky_relu(self.mel_pre(logmel.transpose(1, 2)), 0.1)
        x = F.leaky_relu(self.up1(x), 0.1)
        x = F.leaky_relu(self.up2(x), 0.1)
        x = F.leaky_relu(self.up3(x), 0.1)
        exc = self.src_proj(self.source(f0_hz))
        L = min(x.shape[-1], exc.shape[-1])
        x = x[..., :L] + exc[..., :L]
        x = self.res1(x)
        x = self.res2(x)
        return torch.tanh(self.post(x)).squeeze(1)


class MultiResSTFTLoss(nn.Module):
    def __init__(self, ffts=(256, 512, 1024, 2048), hops=(64, 128, 256, 512), wins=(256, 512, 1024, 2048)):
        super().__init__()
        self.cfgs = list(zip(ffts, hops, wins))

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        L = min(pred.shape[-1], target.shape[-1])
        pred, target = pred[..., :L], target[..., :L]
        total = pred.new_tensor(0.0)
        for n_fft, hop, win in self.cfgs:
            if L < win:
                continue
            window = torch.hann_window(win, device=pred.device, dtype=pred.dtype)
            sp = torch.stft(pred, n_fft, hop, win, window=window, return_complex=True).abs().clamp_min(1e-5)
            st = torch.stft(target, n_fft, hop, win, window=window, return_complex=True).abs().clamp_min(1e-5)
            sc = torch.norm(st - sp, p="fro") / torch.norm(st, p="fro").clamp_min(1e-5)
            mag = F.l1_loss(torch.log(sp), torch.log(st))
            total = total + sc + mag
        return total / len(self.cfgs)
