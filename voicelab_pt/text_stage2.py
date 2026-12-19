"""Stage-2 scaffold: Bengali text vocabulary & Text->RVQ-unit interface (future TTS step).

Connects directly to Stage-1 ContentStyleAE checkpoints (ckpt-pt-stage1) with zero refactoring.
"""
BN_SPECIAL = ["<pad>", "<bos>", "<eos>", "<unk>", " "]
# Core Bengali Unicode block (U+0980..U+09FF) plus common punctuation
BN_CHARS = [chr(cp) for cp in range(0x0981, 0x09FB)] + list(".,!?;:-–—।\"()'")
VOCAB = BN_SPECIAL + BN_CHARS
STOI = {ch: i for i, ch in enumerate(VOCAB)}
ITOS = {i: ch for i, ch in enumerate(VOCAB)}


def encode_bn_text(text: str, add_bos_eos: bool = True):
    """Encode Bengali string to integer token IDs for Stage-2 alignment."""
    unk = STOI["<unk>"]
    ids = [STOI.get(ch, unk) for ch in text.strip()]
    if add_bos_eos:
        ids = [STOI["<bos>"]] + ids + [STOI["<eos>"]]
    return ids


def decode_bn_ids(ids):
    skip = {STOI["<pad>"], STOI["<bos>"], STOI["<eos>"]}
    return "".join(ITOS.get(i, "") for i in ids if i not in skip)
