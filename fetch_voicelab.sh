#!/usr/bin/env bash
set -euo pipefail

clear

REPO_DIR="$HOME/Voice-lab"
REPO_URL="https://github.com/sajiburaonjoy-byte/Voice-lab.git"

echo "=== Clone or Update Voice-lab ==="
if [ -d "$REPO_DIR/.git" ]; then
  cd "$REPO_DIR"
  git -c core.pager=cat fetch --prune origin
  BRANCH="$(git rev-parse --abbrev-ref HEAD)"
  [ "$BRANCH" = "HEAD" ] && BRANCH="main"
  git pull --rebase --autostash origin "$BRANCH" || true
else
  git clone "$REPO_URL" "$REPO_DIR"
  cd "$REPO_DIR"
fi

echo "=== Remote & Branch Info ==="
git remote -v
git -c core.pager=cat status -s
git -c core.pager=cat log -n 3 --oneline

echo "=== Inspect voicelab/fleurs.py around line 190 ==="
if [ -f "voicelab/fleurs.py" ]; then
  nl -ba voicelab/fleurs.py | sed -n '165,215p'
else
  echo "voicelab/fleurs.py not found here; listing voicelab/:"
  ls -la voicelab || true
fi
