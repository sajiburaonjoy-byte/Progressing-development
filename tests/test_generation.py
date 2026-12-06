import os, sys, tempfile
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from voicelab import generation


def test_old_generation_is_wiped_and_same_generation_is_kept():
    with tempfile.TemporaryDirectory() as tmp:
        work = os.path.join(tmp, "work")
        os.makedirs(os.path.join(work, "ckpt")); os.makedirs(os.path.join(work, "cache"))
        open(os.path.join(work, "ckpt", "unitae_voiceonly_v3_s1_k96.npz"), "w").write("old")
        open(os.path.join(work, "state.json"), "w").write("{}")
        assert generation.ensure_fresh(work, log=lambda *_: None) is True
        assert os.listdir(work) == [generation.MARKER]
        os.makedirs(os.path.join(work, "ckpt")); open(os.path.join(work, "ckpt", "new.npz"), "w").write("new")
        assert generation.ensure_fresh(work, log=lambda *_: None) is False
        assert os.path.exists(os.path.join(work, "ckpt", "new.npz"))
        assert generation.ensure_fresh(work, force=True, log=lambda *_: None) is True
        assert not os.path.exists(os.path.join(work, "ckpt"))
        open(os.path.join(work, generation.MARKER), "w").write("g3-old\n"); os.makedirs(os.path.join(work, "ckpt"))
        assert generation.ensure_fresh(work, log=lambda *_: None) is True and not os.path.exists(os.path.join(work, "ckpt"))
    print("old-generation checkpoints/caches are deleted, same generation resumes, --fresh wipes: True")


if __name__ == "__main__":
    test_old_generation_is_wiped_and_same_generation_is_kept()
    print("GENERATION TESTS PASSED")
