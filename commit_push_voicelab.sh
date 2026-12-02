#!/usr/bin/env bash
set -euo pipefail

clear

REPO_DIR="$HOME/Voice-lab"
cd "$REPO_DIR"

if [ -z "$(git config --get user.name || true)" ]; then
  git config user.name "sajiburaonjoy-byte"
fi
if [ -z "$(git config --get user.email || true)" ]; then
  git config user.email "sajiburaonjoy-byte@users.noreply.github.com"
fi

echo "=== 1. Git Status Before Commit ==="
git -c core.pager=cat status -s

echo "=== 2. Staging & Committing Fix ==="
git add voicelab/fleurs.py
if git diff --cached --quiet; then
  echo "No staged changes to commit."
else
  git commit -m "Fix missing/empty temp wav handling in fleurs.fetch"
fi

echo "=== 3. Pushing to origin ==="
BRANCH="$(git rev-parse --abbrev-ref HEAD)"
[ "$BRANCH" = "HEAD" ] && BRANCH="main"
git -c core.pager=cat push origin "$BRANCH"

echo "=== 4. Final Status & Latest Commit ==="
git -c core.pager=cat status -s
git -c core.pager=cat log -n 2 --oneline
