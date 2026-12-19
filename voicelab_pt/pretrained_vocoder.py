"""MIT-licensed pretrained neural vocoder (microsoft/speecht5_hifigan) for 16 kHz 80-bin mel."""
import math
import torch

HF_VOCODER_ID = "microsoft/speecht5_hifigan"
_LN10 = math.log(10.0)


class PretrainedHiFiGAN:
    def __init__(self, model_id: str = HF_VOCODER_ID, device: str = "cpu"):
        from transformers import SpeechT5HifiGan
        self.model_id = model_id
        self.device = device
        self.model = SpeechT5HifiGan.from_pretrained(model_id).to(device)
        self.model.eval()

    @torch.no_grad()
    def render(self, natural_logmel: torch.Tensor) -> torch.Tensor:
        mel10 = (natural_logmel / _LN10).to(self.device)
        wav = self.model(mel10)
        if wav.ndim == 1:
            wav = wav.unsqueeze(0)
        return wav.cpu()
