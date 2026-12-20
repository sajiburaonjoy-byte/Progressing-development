import argparse
import json

import numpy as np
import torch

from .dataset import style_matrix
from .model import Interpreter
from .units import extract_units, load_audio, normalize, speaker_reference

CHUNK = 200


def load_model(path):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    cfg = dict(ck["cfg"])
    model = Interpreter(**cfg)
    model.load_state_dict(ck["model"])
    model.eval()
    return model, ck["scaler"]


@torch.no_grad()
def build_plan(model_path, content_wav, style_wav):
    model, sc = load_model(model_path)
    ct = extract_units(load_audio(content_wav))
    st = extract_units(load_audio(style_wav))
    if ct is None or st is None:
        raise SystemExit("could not find speech units in the given audio")
    tonic, e_ref = speaker_reference([st])
    sn = normalize(st, tonic, e_ref)
    style = torch.as_tensor(style_matrix([sn], sc))[None]
    smask = torch.ones(style.shape[:2], dtype=torch.bool)
    s = model.encode_style(style, smask)

    cn = normalize(ct, 150.0, 60.0)
    content = torch.as_tensor(cn.content)[None]
    n = len(ct)
    cols = {k: [] for k in ["length", "pause_len", "pause_p", "pitch", "slope", "energy"]}
    for a in range(0, n, CHUNK):
        c = content[:, a:a + CHUNK]
        m = torch.ones(c.shape[:2], dtype=torch.bool)
        o = model(c, m, style, smask, s=s)
        cols["length"].append(o["length"][0].numpy())
        cols["pause_len"].append(o["pause_len"][0].numpy())
        cols["pause_p"].append(torch.sigmoid(o["pause_logit"])[0].numpy())
        cols["pitch"].append(o["pitch"][0].numpy())
        cols["slope"].append(o["slope"][0].numpy())
        cols["energy"].append(o["energy"][0].numpy())
    p = {k: np.concatenate(v) for k, v in cols.items()}

    length = np.exp(p["length"] * sc["length"][1] + sc["length"][0])
    pause = np.expm1(np.maximum(p["pause_len"] * sc["pause_len"][1] + sc["pause_len"][0], 0.0)) * 0.05
    pitch = p["pitch"] * sc["pitch"][1] + sc["pitch"][0]
    slope = p["slope"] * sc["slope"][1] + sc["slope"][0]
    energy = p["energy"] * sc["energy"][1] + sc["energy"][0]
    voiced = ct.f0_med > 0
    units = []
    for i in range(n):
        has_pause = bool(p["pause_p"][i] >= 0.5 and i < n - 1)
        units.append({
            "index": i,
            "source_onset_s": round(float(ct.onset[i]), 3),
            "source_offset_s": round(float(ct.offset[i]), 3),
            "length_s": round(float(length[i]), 3),
            "pause_after_s": round(float(pause[i]), 3) if has_pause else 0.0,
            "voiced": bool(voiced[i]),
            "pitch_semitones": round(float(pitch[i]), 2),
            "pitch_hz": round(float(tonic * 2 ** (pitch[i] / 12)), 1) if voiced[i] else 0.0,
            "slope_semitones": round(float(slope[i]), 2) if voiced[i] else 0.0,
            "energy_rel_db": round(float(energy[i]), 2),
        })
    return {"style_reference": {"tonic_hz": round(tonic, 1), "energy_ref_db": round(e_ref, 1)}, "units": units}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--content", required=True)
    ap.add_argument("--style", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    plan = build_plan(a.model, a.content, a.style)
    json.dump(plan, open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print(f"{len(plan['units'])} units written to {a.out}")


if __name__ == "__main__":
    main()
