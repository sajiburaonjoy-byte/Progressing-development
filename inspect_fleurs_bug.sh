#!/usr/bin/env bash
set -euo pipefail

clear

REPO_DIR="$HOME/Voice-lab"
cd "$REPO_DIR"

echo "=== 1. Search scratch / rmtree / makedirs in voicelab/fleurs.py ==="
nl -ba voicelab/fleurs.py | grep -nE "scratch|rmtree|makedirs|_incoming" || true

echo ""
echo "=== 2. Inspect voicelab/fleurs.py around assign & fetch (lines 110-220) ==="
nl -ba voicelab/fleurs.py | sed -n '110,220p'
