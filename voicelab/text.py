"""Bengali text front-end with a FIXED vocabulary.

The vocabulary covers the whole Bengali block + ASCII + common punctuation, so
data added in later training stages never changes token ids and old
checkpoints always stay valid.
"""
import re
import unicodedata

SPECIALS = ["<pad>", "<unk>", "<sil>"]


def _build():
    chars = [chr(c) for c in range(0x0980, 0x0A00)]
    chars += [chr(0x0964), chr(0x0965)]                      # danda, double danda
    chars += [chr(c) for c in range(0x20, 0x7F)]
    chars += ["\u200c", "\u200d", "\u2018", "\u2019", "\u201c", "\u201d", "\u2013", "\u2014", "\u2026"]
    seen, out = set(), []
    for c in chars:
        if c not in seen:
            seen.add(c)
            out.append(c)
    return SPECIALS + out


VOCAB = _build()
STOI = {c: i for i, c in enumerate(VOCAB)}
PAD, UNK, SIL = 0, 1, 2


def normalize(s: str) -> str:
    from .bntext import normalize_text
    s = unicodedata.normalize("NFC", s)
    s = normalize_text(s)
    s = s.replace("\u200b", "").replace("\ufeff", "")
    s = re.sub(r"\s+", " ", s)
    return s.strip()


def encode(s: str, sil: bool = True):
    """Token ids. With sil=True the sentence is wrapped in <sil> tokens, so leading/trailing
    silence in a recording has its own token (essential for clean alignment)."""
    ids = [STOI.get(c, UNK) for c in normalize(s)]
    return [SIL] + ids + [SIL] if sil else ids
