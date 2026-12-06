"""Unconditional audio-unit sequence prior for the pre-text speaking playground.

Learns only from Stage-1 sound-unit sequences. No transcript, phoneme labels, or text conditioning is used.
"""
import os
import numpy as np


def fit_unit_prior(model, dataset, mean, std, save_path=None, seed=0):
    K = int(model.cfg["K"])
    starts = np.full(K, 0.05, dtype=np.float64)
    transitions = np.full((K, K), 0.02, dtype=np.float64)
    trigrams = np.zeros((K, K, K), dtype=np.float32)
    unit_stride = int(model.cfg.get("unit_stride", 1))
    stride = int(model.cfg.get("stride", 1))
    sequences = 0
    rng = np.random.default_rng(seed)
    # Use non-overlapping windows so the prior learns real local order rather than
    # counting the same overlapping frame repeatedly.
    by_file = {}
    for fi, a in dataset.win["train"]:
        if int(a) % 128 == 0:
            by_file.setdefault(int(fi), []).append(int(a))
    for fi, starts_at in sorted(by_file.items()):
        for a in starts_at:
            if a + 128 > len(dataset.mels[fi]):
                continue
            x = dataset.get(fi, a, mean, std, 128)[None]
            frame_units = model.units(x)
            unit_ids = frame_units[::(unit_stride * stride)]
            unit_ids = np.asarray(unit_ids, dtype=np.int64)
            if len(unit_ids) < 2:
                continue
            starts[unit_ids[0]] += 1
            np.add.at(transitions, (unit_ids[:-1], unit_ids[1:]), 1.0)
            if len(unit_ids) >= 3:
                np.add.at(trigrams, (unit_ids[:-2], unit_ids[1:-1], unit_ids[2:]), 1.0)
            sequences += 1
    if sequences == 0:
        raise RuntimeError("no valid training sound-unit sequences were available for the sound prior")
    prior = {"starts": starts, "transitions": transitions, "trigrams": trigrams,
             "sequences": np.array(sequences), "unit_stride": np.array(unit_stride),
             "stride": np.array(stride)}
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        np.savez_compressed(save_path, **prior)
    return prior


def sample_unit_sequence(prior, length, rng=None, temperature=0.85):
    rng = rng or np.random.default_rng()
    starts = np.asarray(prior["starts"], dtype=np.float64)
    trans = np.asarray(prior["transitions"], dtype=np.float64)
    tri = np.asarray(prior.get("trigrams", np.zeros((len(starts),)*3)), dtype=np.float64)
    seq = np.empty(int(length), dtype=np.int64)
    p = starts / starts.sum()
    seq[0] = rng.choice(len(starts), p=p)
    if len(seq) > 1:
        seq[1] = rng.choice(len(starts), p=trans[seq[0]] / trans[seq[0]].sum())
    for i in range(2, len(seq)):
        row = tri[seq[i - 2], seq[i - 1]].copy()
        if row.sum() < 1.0:
            row = trans[seq[i - 1]].copy()
        # Temperature softens dominant transitions without making unseen jumps likely.
        row = np.power(row / max(row.sum(), 1e-12), 1.0 / max(0.2, float(temperature)))
        row /= max(row.sum(), 1e-12)
        seq[i] = rng.choice(len(starts), p=row)
    return seq
