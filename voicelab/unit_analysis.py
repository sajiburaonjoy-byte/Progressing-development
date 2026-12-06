"""Acoustic-unit similarity and cross-speaker usage matrices (no text labels)."""
import json
import os
import numpy as np


def analyze_units(model, dataset, mean, std, out_dir, max_windows_per_speaker=160, seed=41):
    K = int(model.cfg["K"])
    u = int(model.cfg.get("unit_stride", 1))
    r = int(model.cfg.get("stride", 1))
    step = u * r
    rng = np.random.default_rng(seed)
    counts = {s: np.zeros(K, np.float64) for s in dataset.spk}
    prototypes = {s: np.zeros((K, 64), np.float64) for s in dataset.spk}
    proto_n = {s: np.zeros(K, np.float64) for s in dataset.spk}
    transitions = {s: np.zeros((K, K), np.float64) for s in dataset.spk}
    for speaker in dataset.spk:
        files = [i for i, (name, _) in enumerate(dataset.files) if name == speaker]
        candidates = dataset.win["train"]
        candidates = candidates[np.isin(candidates[:, 0], files)] if len(candidates) else candidates
        if len(candidates) > max_windows_per_speaker:
            candidates = candidates[rng.choice(len(candidates), max_windows_per_speaker, replace=False)]
        for fi, start in candidates:
            x = dataset.get(int(fi), int(start), mean, std)
            ids = model.units(x[None])[::step]
            n = min(len(ids), len(x)//step)
            ids = ids[:n]
            if len(ids) > 1:
                np.add.at(transitions[speaker], (ids[:-1], ids[1:]), 1)
            for j, token in enumerate(ids):
                a, b = j*step, min((j+1)*step, len(x))
                if b <= a: continue
                prototypes[speaker][token] += x[a:b].mean(0)
                proto_n[speaker][token] += 1
                counts[speaker][token] += 1
    total = sum((v for v in counts.values()), np.zeros(K))
    global_proto = np.zeros((K, 64), np.float64)
    for s in dataset.spk:
        nz = proto_n[s] > 0
        prototypes[s][nz] /= proto_n[s][nz, None]
        global_proto += prototypes[s] * proto_n[s][:, None]
    global_n = sum((v for v in proto_n.values()), np.zeros(K))
    nz = global_n > 0
    global_proto[nz] /= global_n[nz, None]
    norm = np.linalg.norm(global_proto, axis=1, keepdims=True)
    unit_cos = (global_proto @ global_proto.T) / np.maximum(norm @ norm.T, 1e-8)
    np.fill_diagonal(unit_cos, 1.0)
    speakers = list(dataset.spk)
    dist = np.zeros((len(speakers), len(speakers)), np.float64)
    unit_usage = {}
    for i, a in enumerate(speakers):
        pa = counts[a] / max(counts[a].sum(), 1.0)
        unit_usage[a] = {"active_units": int((counts[a] > 0).sum()),
                         "unit_histogram": counts[a].astype(int).tolist(),
                         "transitions": transitions[a].astype(int).tolist()}
        for j, b in enumerate(speakers):
            pb = counts[b] / max(counts[b].sum(), 1.0)
            dist[i, j] = float(pa @ pb / max(np.linalg.norm(pa)*np.linalg.norm(pb), 1e-12))
    transition_probabilities = {}
    for speaker in speakers:
        mat = transitions[speaker]
        row_sum = mat.sum(axis=1, keepdims=True)
        transition_probabilities[speaker] = (mat / np.maximum(row_sum, 1.0)).astype(np.float32).tolist()
    report = {
        "scope": "training speakers only; no transcripts or phoneme labels",
        "speaker_names": speakers,
        "speaker_unit_distribution_cosine_similarity": dist.tolist(),
        "unit_acoustic_prototype_cosine_similarity": unit_cos.tolist(),
        "unit_usage": unit_usage,
        "speaker_transition_probabilities": transition_probabilities,
        "transition_row_semantics": "row i contains the empirical probability of the next unit j after current unit i; zero rows mean no observed outgoing transition",
        "unit_duration_ms": int(step * 16),
        "interpretation": "These are acoustic-unit distribution/prototype similarities, not proof of phoneme identity or speaker identity."
    }
    os.makedirs(out_dir, exist_ok=True)
    np.savez_compressed(os.path.join(out_dir, "acoustic_unit_matrices.npz"),
                        speaker_similarity=dist.astype(np.float32),
                        unit_similarity=unit_cos.astype(np.float32),
                        global_unit_prototypes=global_proto.astype(np.float32),
                        speaker_transition_probabilities=np.stack([np.asarray(transition_probabilities[s], np.float32) for s in speakers]) if speakers else np.zeros((0, K, K), np.float32))
    with open(os.path.join(out_dir, "acoustic_unit_report.json"), "w") as f:
        json.dump(report, f, indent=2)
    return report
