import inspect, json, pathlib

def main():
    out = pathlib.Path("out")
    out.mkdir(parents=True, exist_ok=True)
    lines = ["=== voicelab 30-Minute Diagnostic Summary ==="]
    fs = out / "FLEURS_STATUS.txt"
    if fs.exists():
        lines.append("\n[FLEURS Status]\n" + fs.read_text(encoding="utf-8").strip())
    for jf in sorted(out.glob("*.json"))[:10]:
        try:
            d = json.loads(jf.read_text(encoding="utf-8"))
            lines.append(f"- {jf.name}: " + str({k: v for k, v in d.items() if isinstance(v, (int, float, str, bool))}))
        except Exception as e:
            lines.append(f"- {jf.name}: parse error ({e})")
    wavs = sorted(out.rglob("*.wav"))
    lines.append(f"\n[Listening Samples]: {len(wavs)}")
    try:
        from voicelab.unitlab import UnitAE
        lines.append(f"[UnitAE default K]: {inspect.signature(UnitAE.__init__).parameters['K'].default}")
    except Exception as e:
        lines.append(f"[UnitAE check failed]: {e}")
    txt = "\n".join(lines) + "\n"
    (out / "AB_DIAGNOSIS.txt").write_text(txt, encoding="utf-8")
    print(txt)

if __name__ == "__main__":
    main()
