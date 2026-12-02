#!/usr/bin/env bash
set -euo pipefail

clear

REPO_DIR="$HOME/Voice-lab"
RUNNER="$HOME/run.sh"

cd "$REPO_DIR"
git -c core.pager=cat status -s
git -c core.pager=cat log -n 2 --oneline

cp "$REPO_DIR/tools/termux_run.sh" "$RUNNER"
chmod +x "$RUNNER"

echo "=== Starting prototype training (15 min) via bash ~/run.sh test ==="
bash "$RUNNER" test
