"""MIT-licensed SpeechT5HifiGan wrapper using exact SpeechT5 Slaney log10 amplitude mel."""
import torch

HF_VOCODER_ID = "microsoft/speecht5_hifigan"


class PretrainedHiFiGAN:
    def __init__(self, model_id: str = HF_VOCODER_ID, device: str = "cpu"):
        from transformers import SpeechT5HifiGan
        self.model_id = model_id
        self.device = device
        self.model = SpeechT5HifiGan.from_pretrained(model_id).to(device)
        self.model.eval()

    @torch.no_grad()
    def render(self, speecht5_log10_mel: torch.Tensor) -> torch.Tensor:
        """Convert (B, T, 80) exact SpeechT5 log10 amplitude mel -> (B, L) 16 kHz wav."""
        wav = self.model(speecht5_log10_mel.to(self.device))
        if wav.ndim == 1:
            wav = wav.unsqueeze(0)
        return wav.cpu()
