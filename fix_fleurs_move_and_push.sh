#!/usr/bin/env bash
set -euo pipefail

clear

REPO_DIR="$HOME/Voice-lab"
cd "$REPO_DIR"

echo "=== 1. Hardening voicelab/fleurs.py fetch() ==="
python3 - <<'PY'
from pathlib import Path

p = Path("voicelab/fleurs.py")
src = p.read_text(encoding="utf-8")

old_move_block = """    for it, nm, tmp_path in zip(items, names, tmp_paths):
        d = os.path.join(out, nm); os.makedirs(d, exist_ok=True)
        dst = os.path.join(d, f"fleurs_{it['split']}_{it['id']}.wav")
        if not os.path.isfile(tmp_path):
            raise FileNotFoundError(f"Missing temp audio before move: {tmp_path} -> {dst}")
        os.replace(tmp_path, dst)
        it["spk"] = nm"""

new_move_block = """    kept_items = []
    for it, nm, tmp_path in zip(items, names, tmp_paths):
        d = os.path.join(out, nm); os.makedirs(d, exist_ok=True)
        dst = os.path.join(d, f"fleurs_{it['split']}_{it['id']}.wav")
        if not tmp_path or not os.path.isfile(tmp_path) or os.path.getsize(tmp_path) <= 44:
            log(f"  skip missing/empty wav before move: {tmp_path} -> {dst}")
            continue
        os.replace(tmp_path, dst)
        it["spk"] = nm
        kept_items.append(it)
    if not kept_items:
        raise SystemExit("nothing moved")
    items = kept_items"""

assert old_move_block in src, "Target move block not found in voicelab/fleurs.py"
p.write_text(src.replace(old_move_block, new_move_block, 1), encoding="utf-8")
print("Hardened move loop in voicelab/fleurs.py.")
PY

echo "=== 2. Compile check & Git Diff ==="
python3 -m compileall -q voicelab tests
git -c core.pager=cat diff voicelab/fleurs.py

echo "=== 3. Commit & Push to origin/main ==="
git add voicelab/fleurs.py
if ! git diff --cached --quiet; then
  git commit -m "Skip missing wav safely during fleurs shard move"
fi
BRANCH="$(git rev-parse --abbrev-ref HEAD)"
[ "$BRANCH" = "HEAD" ] && BRANCH="main"
git -c core.pager=cat push origin "$BRANCH"
git -c core.pager=cat log -n 2 --oneline
