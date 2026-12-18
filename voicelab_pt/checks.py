"""Quick sanity checks for voicelab_pt Step 1 (works with or without torch installed)."""
import numpy as np
from voicelab_pt.audio_pt import SR, extract_features


def run():
    t = np.linspace(0, 1.0, SR, endpoint=False, dtype=np.float32)
    fake = 0.2 * np.sin(2 * np.pi * 220 * t) + 0.05 * np.sin(2 * np.pi * 440 * t)
    raw, norm, mu, sd = extract_features(fake)
    assert raw.shape == norm.shape and raw.shape[1] == 80, f"bad shape: {raw.shape}"
    mean_err = float(np.abs(norm.mean(axis=0)).max())
    assert mean_err < 1e-4, f"CMVN mean error too high: {mean_err}"
    print(f"Step 1 OK | frames={raw.shape[0]} mels={raw.shape[1]} | cmvn_max_mean_err={mean_err:.2e}")
    try:
        import torch
        print(f"PyTorch: {torch.__version__} | threads={torch.get_num_threads()}")
    except ImportError:
        print("PyTorch: লোকালে ইনস্টল নেই (GitHub Actions CPU-তে অটো-ইনস্টল হবে — কোনো সমস্যা নেই)")


if __name__ == "__main__":
    run()
