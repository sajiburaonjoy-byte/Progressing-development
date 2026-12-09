"""Small CPU neural sequence memory for pre-text acoustic-unit generation.

It predicts the next learned acoustic unit from a short history of units. It has
no transcript, phoneme labels, speaker IDs, or text-conditioning path.
"""
import json
import os
import numpy as np


class UnitSequenceMemory:
    def __init__(self, units, context=16, dim=32, hidden=192, seed=17):
        self.units = int(units)
        self.context = int(context)
        self.dim = int(dim)
        self.hidden = int(hidden)
        self.start_contexts = np.zeros((0, self.context), dtype=np.int64)
        if self.units < 2 or self.context < 2:
            raise ValueError("units and context must both be at least 2")
        r = np.random.default_rng(seed)
        self.p = {
            "emb": (r.normal(0, 0.08, (self.units, self.dim))).astype(np.float32),
            "w1": (r.normal(0, np.sqrt(2/(self.context*self.dim+self.hidden)), (self.context*self.dim, self.hidden))).astype(np.float32),
            "b1": np.zeros(self.hidden, np.float32),
            "w2": (r.normal(0, 0.02, (self.hidden, self.units))).astype(np.float32),
            "b2": np.zeros(self.units, np.float32),
        }

    def initialize_from_similarity(self, similarity):
        """Seed token embeddings from the measured acoustic-unit similarity matrix."""
        S = np.asarray(similarity, np.float64)
        if S.shape != (self.units, self.units) or not np.isfinite(S).all():
            raise ValueError("unit similarity matrix must be finite and shaped (units, units)")
        S = (S + S.T) * 0.5
        values, vectors = np.linalg.eigh(S)
        order = np.argsort(values)[::-1]
        values, vectors = values[order], vectors[:, order]
        keep = min(self.dim, int(np.sum(values > 1e-8)))
        seeded = np.zeros((self.units, self.dim), np.float32)
        if keep:
            seeded[:, :keep] = (vectors[:, :keep] * np.sqrt(np.maximum(values[:keep], 0.0))[None, :]).astype(np.float32)
            scale = float(np.sqrt(np.mean(seeded[:, :keep] ** 2)))
            if scale > 1e-8:
                seeded[:, :keep] *= np.float32(0.08 / scale)
        self.p["emb"] = seeded
        return {"method": "positive-eigenvector-factorization", "matrix_shape": list(S.shape),
                "embedding_dim": self.dim, "retained_dimensions": keep}

    def _forward(self, x):
        e = self.p["emb"][x].reshape(len(x), -1)
        h0 = e @ self.p["w1"] + self.p["b1"]
        h = np.tanh(h0)
        logits = h @ self.p["w2"] + self.p["b2"]
        logits -= logits.max(axis=1, keepdims=True)
        exp = np.exp(logits)
        prob = exp / np.maximum(exp.sum(axis=1, keepdims=True), 1e-12)
        return e, h, prob

    def fit(self, sequences, steps=1200, batch=256, lr=0.001, seed=23):
        valid = [np.asarray(seq, np.int64) for seq in sequences if len(seq) > self.context]
        pair_count = sum(len(seq) - self.context for seq in valid)
        if pair_count < 8:
            raise ValueError("not enough acoustic-unit sequences to train neural memory")
        self.start_contexts = np.stack([seq[:self.context] for seq in valid]).astype(np.int64)
        X = np.empty((pair_count, self.context), np.int64)
        Y = np.empty(pair_count, np.int64)
        cursor = 0
        for seq in valid:
            count = len(seq) - self.context
            for j in range(count):
                X[cursor+j] = seq[j:j+self.context]
                Y[cursor+j] = seq[j+self.context]
            cursor += count
        rng = np.random.default_rng(seed)
        m = {k: np.zeros_like(v) for k, v in self.p.items()}
        v = {k: np.zeros_like(x) for k, x in self.p.items()}
        beta1, beta2, eps = 0.9, 0.999, 1e-8
        nsteps = max(1, int(steps)); losses = []
        for step in range(1, nsteps + 1):
            ix = rng.integers(0, len(X), size=min(int(batch), len(X)))
            xb, yb = X[ix], Y[ix]
            e, h, prob = self._forward(xb)
            loss = -np.log(np.maximum(prob[np.arange(len(yb)), yb], 1e-9)).mean()
            dz = prob
            dz[np.arange(len(yb)), yb] -= 1.0
            dz /= len(yb)
            grads = {}
            grads["w2"] = h.T @ dz
            grads["b2"] = dz.sum(0)
            dh = dz @ self.p["w2"].T
            dh0 = dh * (1.0 - h*h)
            grads["w1"] = e.T @ dh0
            grads["b1"] = dh0.sum(0)
            de = dh0 @ self.p["w1"].T
            dem = de.reshape(len(yb), self.context, self.dim)
            gemb = np.zeros_like(self.p["emb"])
            np.add.at(gemb, xb.reshape(-1), dem.reshape(-1, self.dim))
            grads["emb"] = gemb
            for k in self.p:
                m[k] = beta1*m[k] + (1-beta1)*grads[k]
                v[k] = beta2*v[k] + (1-beta2)*(grads[k]*grads[k])
                mh = m[k] / (1-beta1**step)
                vh = v[k] / (1-beta2**step)
                self.p[k] -= lr * mh / (np.sqrt(vh) + eps)
            if step == 1 or step % max(1, nsteps//10) == 0:
                losses.append(float(loss))
        pred = self.predict(X)
        accuracy = float((pred == Y).mean())
        return {"training_pairs": int(len(X)), "steps": nsteps,
                "loss_checkpoints": losses, "training_next_unit_accuracy": accuracy,
                "context_units": self.context, "embedding_dim": self.dim,
                "hidden_dim": self.hidden}

    def predict(self, contexts):
        x = np.asarray(contexts, np.int64)
        return self._forward(x)[2].argmax(1)

    def evaluate(self, sequences):
        xs, ys = [], []
        for seq in sequences:
            s = np.asarray(seq, np.int64)
            for i in range(self.context, len(s)):
                xs.append(s[i-self.context:i]); ys.append(s[i])
        if not ys:
            return {"pairs": 0, "next_unit_accuracy": None, "cross_entropy": None}
        X = np.asarray(xs, np.int64); Y = np.asarray(ys, np.int64)
        losses = []
        preds = []
        for start in range(0, len(X), 1024):
            _, _, prob = self._forward(X[start:start+1024])
            target = Y[start:start+1024]
            losses.extend((-np.log(np.maximum(prob[np.arange(len(target)), target], 1e-9))).tolist())
            preds.extend(prob.argmax(1).tolist())
        return {"pairs": int(len(Y)), "next_unit_accuracy": float(np.mean(np.asarray(preds) == Y)),
                "cross_entropy": float(np.mean(losses))}

    def generate(self, length, seed=0, temperature=0.9, top_k=12):
        rng = np.random.default_rng(seed)
        if len(self.start_contexts):
            seq = self.start_contexts[int(rng.integers(len(self.start_contexts)))].tolist()
        else:
            # Untrained fallback is deterministic and explicitly not data-grounded.
            seq = [0 for _ in range(self.context)]
        for _ in range(max(0, int(length)-self.context)):
            x = np.asarray(seq[-self.context:], np.int64)[None]
            prob = self._forward(x)[2][0].astype(np.float64)
            t = max(0.25, float(temperature))
            prob = np.power(np.maximum(prob, 1e-12), 1.0/t)
            if 0 < int(top_k) < len(prob):
                keep = np.argpartition(prob, -int(top_k))[-int(top_k):]
                mask = np.zeros_like(prob); mask[keep] = prob[keep]; prob = mask
            prob /= prob.sum()
            seq.append(int(rng.choice(self.units, p=prob)))
        return np.asarray(seq[:int(length)], np.int64)

    def save(self, path, report=None):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        meta = {"units": self.units, "context": self.context, "dim": self.dim,
                "hidden": self.hidden, "report": report or {}}
        arr = {"meta": np.frombuffer(json.dumps(meta).encode(), np.uint8),
               "start_contexts": self.start_contexts.astype(np.int64)}
        arr.update({"p/"+k: v for k, v in self.p.items()})
        tmp = path + ".tmp.npz"
        np.savez_compressed(tmp, **arr); os.replace(tmp, path)

    @classmethod
    def load(cls, path):
        z = np.load(path, allow_pickle=False)
        meta = json.loads(bytes(z["meta"]).decode())
        obj = cls(meta["units"], meta["context"], meta["dim"], meta["hidden"])
        for k in obj.p:
            obj.p[k] = z["p/"+k].astype(np.float32)
        if "start_contexts" in z.files:
            obj.start_contexts = z["start_contexts"].astype(np.int64)
        return obj, meta


def collect_sequences(model, dataset, mean, std, group="train", max_windows=12000, seed=31):
    """Extract sequences from one explicit split; only group=train may be used for fitting."""
    windows = dataset.win[group]
    if len(windows) > max_windows:
        rng = np.random.default_rng(seed)
        windows = windows[rng.choice(len(windows), max_windows, replace=False)]
    duration = int(model.cfg["stride"] * model.cfg.get("unit_stride", 1))
    sequences = []
    for fi, start in windows:
        x = dataset.get(int(fi), int(start), mean, std)[None]
        ids = model.units(x)[::duration]
        if len(ids) > 2:
            sequences.append(ids.astype(np.int64))
    if not sequences and group == "train":
        raise RuntimeError("no training-speaker unit sequences available")
    return sequences
