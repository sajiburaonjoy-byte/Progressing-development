#!/usr/bin/env bash
set -euo pipefail

clear

REPO_DIR="$HOME/Voice-lab"
cd "$REPO_DIR"

echo "=== 1. Inspecting voicelab/fleurs.py (170-200) & voicelab/hfsource.py ==="
nl -ba voicelab/fleurs.py | sed -n '170,200p'
echo "--- voicelab/hfsource.py ---"
nl -ba voicelab/hfsource.py | sed -n '1,70p'

echo "=== 2. Applying safe fix in voicelab/fleurs.py ==="
python3 - <<'PY'
import re
from pathlib import Path

p = Path("voicelab/fleurs.py")
src = p.read_text(encoding="utf-8")

# Already patched guard
if "valid_pairs =" in src:
    print("Already patched.")
else:
    pattern = re.compile(
        r"([ \t]*)names = assign\(sigs, \[i\[\"gender\"\] for i in items\], os\.path\.join\(wd, \"speakers\.json\"\)\)\r?\n"
        r"\1for it, nm in zip\(items, names\):\r?\n"
        r"\1[ \t]+d = os\.path\.join\(out, nm\); os\.makedirs\(d, exist_ok=True\)\r?\n"
        r"\1[ \t]+dst = os\.path\.join\(d, f\"fleurs_\{it\['split'\]\}_\{it\['id'\]\}\.wav\"\); os\.replace\(it\.pop\(\"tmp\"\), dst\); it\[\"spk\"\] = nm",
        re.MULTILINE,
    )
    m = pattern.search(src)
    assert m, "Could not match target block in voicelab/fleurs.py"
    ind = m.group(1)
    replacement = (
        f"{ind}valid_pairs = []\n"
        f"{ind}for it, sg in zip(items, sigs):\n"
        f"{ind}    tmp_path = it.pop(\"tmp\", None)\n"
        f"{ind}    if tmp_path and os.path.isfile(tmp_path) and os.path.getsize(tmp_path) > 44:\n"
        f"{ind}        valid_pairs.append((it, sg, tmp_path))\n"
        f"{ind}    else:\n"
        f"{ind}        log(f\"  skip missing/empty wav for {{it.get('split')}}_{{it.get('id')}}: {{tmp_path}}\")\n"
        f"{ind}if not valid_pairs:\n"
        f"{ind}    raise SystemExit(\"nothing valid fetched\")\n"
        f"{ind}items = [x[0] for x in valid_pairs]\n"
        f"{ind}sigs = [x[1] for x in valid_pairs]\n"
        f"{ind}tmp_paths = [x[2] for x in valid_pairs]\n"
        f"{ind}names = assign(sigs, [i[\"gender\"] for i in items], os.path.join(wd, \"speakers.json\"))\n"
        f"{ind}for it, nm, tmp_path in zip(items, names, tmp_paths):\n"
        f"{ind}    d = os.path.join(out, nm); os.makedirs(d, exist_ok=True)\n"
        f"{ind}    dst = os.path.join(d, f\"fleurs_{{it['split']}}_{{it['id']}}.wav\")\n"
        f"{ind}    if not os.path.isfile(tmp_path):\n"
        f"{ind}        raise FileNotFoundError(f\"Missing temp audio before move: {{tmp_path}} -> {{dst}}\")\n"
        f"{ind}    os.replace(tmp_path, dst)\n"
        f"{ind}    it[\"spk\"] = nm"
    )
    p.write_text(src[:m.start()] + replacement + src[m.end():], encoding="utf-8")
    print("Patched voicelab/fleurs.py successfully.")
PY

echo "=== 3. Syntax check on voicelab & tests ==="
python3 -m compileall -q voicelab tests

echo "=== 4. Git Diff ==="
git -c core.pager=cat diff voicelab/fleurs.py
