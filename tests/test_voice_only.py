"""Voice-only Stage-1 dataset and reference-carrier checks."""
import os, sys, tempfile
import numpy as np
from scipy.io import wavfile
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from voicelab import generation,  stage1, audio, sound_prior, unit_memory, prosody_memory
from voicelab.unitlab import UnitAE


def voice(seed, seconds=20):
    rng = np.random.default_rng(seed)
    n = seconds * audio.SR
    t = np.arange(n) / audio.SR
    f0 = 105 + 17 * seed
    y = (0.55 * np.sin(2*np.pi*f0*t) + 0.22*np.sin(2*np.pi*2*f0*t)
         + 0.10*np.sin(2*np.pi*3*f0*t))
    env = 0.35 + 0.25*np.sin(2*np.pi*2.1*t)
    y *= env
    # Short natural pauses, but keep enough active frames for Stage-1 windows.
    for start in range(1, seconds, 2):
        a, b = int(start*audio.SR), int((start+0.18)*audio.SR)
        y[a:b] *= 0.03
    y += rng.normal(0, 0.0005, n)
    return (y / max(1e-8, np.abs(y).max()) * 0.65).astype(np.float32)


def main():
    tmp = tempfile.mkdtemp(prefix="voice-only-")
    # PCM integers must be normalized before they enter STFT/log-mel processing.
    pcm_path = os.path.join(tmp, "pcm_check.wav")
    tone = (0.5 * np.sin(2*np.pi*220*np.arange(audio.SR)/audio.SR) * 32767).astype(np.int16)
    wavfile.write(pcm_path, audio.SR, tone)
    pcm_read = audio.read_wav(pcm_path)
    assert 0.48 < np.max(np.abs(pcm_read)) < 0.52, float(np.max(np.abs(pcm_read)))
    stereo_path = os.path.join(tmp, "pcm_stereo_check.wav")
    wavfile.write(stereo_path, audio.SR, np.stack([tone, tone], axis=1))
    stereo_read = audio.read_wav(stereo_path)
    assert 0.48 < np.max(np.abs(stereo_read)) < 0.52, float(np.max(np.abs(stereo_read)))
    root = os.path.join(tmp, "audio")
    os.makedirs(root)
    for i, name in enumerate(("speaker1", "speaker2", "speaker3", "speaker4", "speaker5"), 1):
        d = os.path.join(root, name); os.makedirs(d)
        wavfile.write(os.path.join(d, f"{name}.wav"), audio.SR, (voice(i)*32767).astype(np.int16))
        if name == "speaker5":
            open(os.path.join(d, ".situation"), "w").close()
    found = stage1.list_files(root)
    names = {s for s, _ in found}
    assert names == {"speaker1", "speaker2", "speaker3", "speaker4"}, names

    work = os.path.join(tmp, "work")
    D = stage1.Data(root, work, denoise=0, log=lambda *_: None,
                    train_speakers=("speaker1", "speaker2", "speaker3"),
                    held_out_speakers=("speaker4",))
    assert D.spk == ["speaker1", "speaker2", "speaker3"], D.spk
    assert D.held_spk == ["speaker4"], D.held_spk
    assert len(D.win["train"]) > 0 and len(D.win["unseen"]) > 0
    train_speaker_ids = D.spk_of[D.win["train"][:, 0]]
    speaker_mass = {name: float(D.p[train_speaker_ids == D.spk_names.index(name)].sum()) for name in D.spk}
    assert max(speaker_mass.values()) - min(speaker_mass.values()) < 1e-6, speaker_mass
    assert all(D.files[i][0] != "speaker4" for i, _ in D.win["train"])
    assert all(D.files[i][0] == "speaker4" for i, _ in D.win["unseen"])

    # The pre-text generator learns transitions between the learned sound units.
    unit_model = UnitAE(K=16, unit_stride=4)
    matrix_report = __import__("voicelab.unit_analysis", fromlist=["analyze_units"]).analyze_units(
        unit_model, D, np.zeros(64, np.float32), np.ones(64, np.float32), os.path.join(tmp, "matrix"))
    assert matrix_report["speaker_names"] == ["speaker1", "speaker2", "speaker3"]
    for speaker, matrix in matrix_report["speaker_transition_probabilities"].items():
        rows = np.asarray(matrix)
        observed = np.asarray(matrix_report["unit_usage"][speaker]["transitions"]).sum(1) > 0
        assert np.allclose(rows[observed].sum(1), 1.0, atol=1e-5)
    prior = sound_prior.fit_unit_prior(unit_model, D, np.zeros(64, np.float32), np.ones(64, np.float32))
    seq = sound_prior.sample_unit_sequence(prior, 24, rng=np.random.default_rng(5))
    assert len(seq) == 24 and np.all((seq >= 0) & (seq < 16))
    assert int(prior["sequences"]) > 0

    seqs = unit_memory.collect_sequences(unit_model, D, np.zeros(64, np.float32), np.ones(64, np.float32), max_windows=40)
    memory = unit_memory.UnitSequenceMemory(16, context=4, dim=8, hidden=24)
    init_report = memory.initialize_from_similarity(
        np.asarray(matrix_report["unit_acoustic_prototype_cosine_similarity"], np.float32))
    assert init_report["retained_dimensions"] > 0
    mem_report = memory.fit(seqs, steps=35, batch=32)
    assert mem_report["training_pairs"] > 0 and np.isfinite(mem_report["training_next_unit_accuracy"])
    generated_ids = memory.generate(20, seed=3)
    assert generated_ids.shape == (20,) and np.all((generated_ids >= 0) & (generated_ids < 16))
    assert any(np.array_equal(generated_ids[:memory.context], row) for row in memory.start_contexts)
    unseen_sequences = unit_memory.collect_sequences(unit_model, D, np.zeros(64, np.float32), np.ones(64, np.float32), group="unseen", max_windows=20)
    assert memory.evaluate(unseen_sequences)["pairs"] > 0
    mem_path = os.path.join(tmp, "unit_memory.npz")
    memory.save(mem_path, mem_report)
    loaded_memory, _ = unit_memory.UnitSequenceMemory.load(mem_path)
    assert np.array_equal(generated_ids, loaded_memory.generate(20, seed=3))

    ref = os.path.join(tmp, "reference.wav")
    wavfile.write(ref, audio.SR, (voice(8)*32767).astype(np.int16))
    y, envelope = stage1.reference_voice_profile(ref)
    assert len(y) >= audio.SR and envelope.shape == (audio.N_MELS,)
    assert np.isfinite(envelope).all()
    mean, std = D.stats()
    out = os.path.join(tmp, "out")
    stage1.samples(unit_model, D, mean, std, out, n=1, L=128, reference_voice=ref, prior=prior)
    made = os.listdir(os.path.join(out, "samples"))
    assert any("unseenW1" in f and "00_unseen_original" in f for f in made), made
    assert any("unseenW1" in f and "11_reference_sounds_with_unseen_tone" in f for f in made), made
    assert any("unseenW1" in f and "12_unseen_words_in_reference_voice" in f for f in made), made
    assert "READ_ME.txt" in made and os.path.exists(os.path.join(out, "EXPERIMENT_ROLES.txt"))
    roles = open(os.path.join(out, "EXPERIMENT_ROLES.txt")).read()
    assert "NOT SPEAKERS" in roles and "UNSEEN speaker" in roles

    # Full CLI smoke: a fresh voice-only checkpoint, explicit unseen split, prior and reference render.
    smoke_work, smoke_out = os.path.join(tmp, "smoke_work"), os.path.join(tmp, "smoke_out")
    stage1.main(["--audio", root, "--work", smoke_work, "--out", smoke_out,
                 "--steps", "3", "--K", "16", "--denoise", "0",
                 "--train-speakers", "speaker1", "speaker2", "speaker3",
                 "--held-out-speakers", "speaker4", "--samples", "1",
                 "--reference-voice", ref, "--reference-speaker", "speaker1", "--extra-samples"])
    assert os.path.exists(os.path.join(smoke_work, "ckpt", "sound_prior_" + generation.GENERATION + ".npz"))
    assert any("unseenW1" in f and "12_unseen_words_in_reference_voice" in f for f in os.listdir(os.path.join(smoke_out, "samples")))
    names = os.listdir(os.path.join(smoke_out, "samples"))
    assert any("R-speaker1" in f for f in names) and any("extra_" in f for f in names), names
    assert os.path.exists(os.path.join(smoke_out, "acoustic_unit_matrices.npz"))
    assert os.path.exists(os.path.join(smoke_out, "prosody_memory.npz"))
    assert os.path.exists(os.path.join(smoke_out, "unit_memory_report.json"))
    # Two-speaker similarity must not collapse to the artificial cosine value -1.
    rows = {
        "female": np.array([[220, 180, 280, 220], [0.8, 0.5, 0.95, 0.8], [0.4, 0.1, 0.8, 0.4], [1400, 900, 2200, 1400], [0.2, 0.1, 0.4, 0.2], [0, -10, 10, 0]], np.float32),
        "male": np.array([[130, 100, 180, 130], [0.7, 0.4, 0.9, 0.7], [0.3, 0.1, 0.6, 0.3], [1100, 700, 1800, 1100], [0.2, 0.1, 0.4, 0.2], [0, -8, 8, 0]], np.float32),
    }
    _, _, _, sim2 = prosody_memory._speaker_profile_similarity(rows, ["female", "male"])
    assert np.allclose(np.diag(sim2), 1.0) and 0.0 <= sim2[0, 1] < 1.0, sim2

    feat = prosody_memory.waveform_features(voice(9))
    assert feat.shape[1] == 6 and np.isfinite(feat).all()
    assert np.median(feat[:, 0][feat[:, 0] > 0]) > 100
    print("voice-only checks PASS: situation exclusion, unseen-speaker split, acoustic-unit matrices, neural unit memory, reference-voice style and autonomous CLI synthesis")


if __name__ == "__main__":
    main()
