#!/usr/bin/env bash
set -euo pipefail

clear

REPO_DIR="$HOME/Voice-lab"
cd "$REPO_DIR"

python3 - <<'PY'
from pathlib import Path

p = Path("voicelab/fleurs.py")
src = p.read_text(encoding="utf-8")

old_block = """    names = assign(sigs, [i["gender"] for i in items], os.path.join(wd, "speakers.json"))
    for it, nm in zip(items, names):
        d = os.path.join(out, nm); os.makedirs(d, exist_ok=True)
        dst = os.path.join(d, f"fleurs_{it['split']}_{it['id']}.wav"); os.replace(it.pop("tmp"), dst); it["spk"] = nm"""

new_block = """    valid_pairs = []
    for it, sg in zip(items, sigs):
        tmp_path = it.pop("tmp", None)
        if tmp_path and os.path.isfile(tmp_path) and os.path.getsize(tmp_path) > 44:
            valid_pairs.append((it, sg, tmp_path))
        else:
            log(f"  skip missing/empty wav for {it.get('split')}_{it.get('id')}: {tmp_path}")
    if not valid_pairs:
        raise SystemExit("nothing valid fetched")
    items = [x[0] for x in valid_pairs]
    sigs = [x[1] for x in valid_pairs]
    tmp_paths = [x[2] for x in valid_pairs]
    names = assign(sigs, [i["gender"] for i in items], os.path.join(wd, "speakers.json"))
    for it, nm, tmp_path in zip(items, names, tmp_paths):
        d = os.path.join(out, nm); os.makedirs(d, exist_ok=True)
        dst = os.path.join(d, f"fleurs_{it['split']}_{it['id']}.wav")
        if not os.path.isfile(tmp_path):
            raise FileNotFoundError(f"Missing temp audio before move: {tmp_path} -> {dst}")
        os.replace(tmp_path, dst)
        it["spk"] = nm"""

assert old_block in src, "Expected target block not found in voicelab/fleurs.py"
p.write_text(src.replace(old_block, new_block, 1), encoding="utf-8")
print("Updated voicelab/fleurs.py successfully.")
PY

echo "=== Git Diff (voicelab/fleurs.py) ==="
git -c core.pager=cat diff voicelab/fleurs.py

echo "=== Workflow & Runner Check ==="
ls -la .github/workflows tools || true
for wf in .github/workflows/*.yml .github/workflows/*.yaml; do
  [ -f "$wf" ] && echo "--- $wf ---" && sed -n '1,120p' "$wf"
done
