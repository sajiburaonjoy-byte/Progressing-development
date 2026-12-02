"""Chunk-capable vocal extraction using stereo evidence and conservative spectral masking."""
import numpy as np
from .. import audio
class VocalExtractor:
    def __init__(self,seed=0): self.seed=seed
    def extract_voice(self,mid,side=None):
        y=np.asarray(mid,np.float64)
        if side is None: return y.copy()
        S=audio.stft(y); Q=audio.stft(np.asarray(side,np.float64))[:len(S)]
        ratio=np.abs(Q)/(np.abs(S)+1e-9)
        mask=np.clip(1-ratio**2,0,1)**2
        # Conservative attenuation: preserve bins where stereo evidence is weak.
        return audio.istft(S*mask,len(y))
def extract_voice(mid,side=None): return VocalExtractor().extract_voice(mid,side)
