"""Connection point for the owner's NLP component.

The TTS model accepts an optional per-token feature matrix (cfg.tfeat_dim columns) that is ADDED to the
character embeddings.  Any NLP component only has to implement TextFeatureProvider; nothing else changes.
Zero features = no effect, so the model also works without NLP.

Tokens are those of text.encode(s)  ( <sil> + characters + <sil> ), so features have len(tokens) rows.
"""
from typing import Protocol
import numpy as np
from . import text

FEATURE_NAMES = ["sentence_is_question", "sentence_is_exclamation", "inside_quote", "after_comma",
                 "relative_position_in_sentence", "is_sentence_final", "is_digit", "is_emphasis_marked"]


class TextFeatureProvider(Protocol):
    dim: int
    def features(self, s: str) -> np.ndarray:        # -> (len(text.encode(s)), dim) float32
        ...


class PunctuationFeatures:
    """Simple rule-based stand-in so the hook is testable today; the NLP component replaces it later."""
    dim = len(FEATURE_NAMES)

    def features(self, s):
        s = text.normalize(s); n = len(s)
        F = np.zeros((n + 2, self.dim), np.float32)         # rows 0 and n+1 are <sil>
        start, in_q, after_comma = 0, False, False
        for i, ch in enumerate(s):
            r = i + 1
            if ch in ('"', '\u201c', '\u201d'):
                in_q = not in_q
            F[r, 2] = float(in_q); F[r, 3] = float(after_comma)
            after_comma = ch in ",\u060c"
            F[r, 6] = float("\u09e6" <= ch <= "\u09ef" or ch.isdigit())
            if ch in "\u0964?!.":
                F[start + 1:r + 1, 0] = float(ch == "?"); F[start + 1:r + 1, 1] = float(ch == "!")
                F[start + 1:r + 1, 4] = np.linspace(0, 1, r - start); F[r, 5] = 1.0
                start = i + 1
        if start < n:
            F[start + 1:n + 1, 4] = np.linspace(0, 1, n - start)
        return F
