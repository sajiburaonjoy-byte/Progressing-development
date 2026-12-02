#!/usr/bin/env bash
set -euo pipefail

clear

REPO_DIR="$HOME/Voice-lab"
GH_USER="sajiburaonjoy-byte"
REPO_NAME="Voice-lab"
WORKFLOW_FILE="train.yml"
REF_BRANCH="main"

if [ ! -d "$REPO_DIR/.git" ]; then
  echo "ত্রুটি: $REPO_DIR পাওয়া যায়নি।"
  exit 1
fi

cd "$REPO_DIR"

echo "=== 1. Repository & Runner Check ==="
git -c core.pager=cat status -s
git -c core.pager=cat log -n 2 --oneline
echo "--- tools/termux_run.sh ---"
sed -n '1,120p' tools/termux_run.sh || true

# আগে সেভ করা ক্রেডেনশিয়াল থেকে টোকেন নেওয়া (না থাকলে চাইলে ইনপুট নেওয়া)
GH_TOKEN=""
if [ -f "$HOME/.git-credentials" ]; then
  GH_TOKEN="$(sed -n "s|^https://[^:]*:\([^@]*\)@github\.com.*|\1|p" "$HOME/.git-credentials" | head -n 1 || true)"
fi

if [ -z "$GH_TOKEN" ]; then
  read -r -s -p "GitHub Personal Access Token (PAT) পেস্ট করে Enter চাপুন: " GH_TOKEN
  echo ""
fi

if [ -z "$GH_TOKEN" ]; then
  echo "ত্রুটি: টোকেন পাওয়া যায়নি।"
  exit 1
fi

if ! command -v curl >/dev/null 2>&1; then
  echo "=== 2. Installing curl ==="
  pkg update -y && pkg install -y curl
fi

echo "=== 3. Dispatching Prototype Train Workflow (~15 min, 1 round) ==="
HTTP_CODE="$(curl -s -o /tmp/gh_dispatch_resp.txt -w "%{http_code}" \
  -X POST \
  -H "Accept: application/vnd.github+json" \
  -H "Authorization: Bearer ${GH_TOKEN}" \
  -H "X-GitHub-Api-Version: 2022-11-28" \
  "https://api.github.com/repos/${GH_USER}/${REPO_NAME}/actions/workflows/${WORKFLOW_FILE}/dispatches" \
  -d "{\"ref\":\"${REF_BRANCH}\",\"inputs\":{\"minutes\":\"15\",\"fleurs_utts\":\"1000\",\"fleurs_split\":\"train\",\"units\":\"96\",\"rounds\":\"1\",\"budget\":\"500\"}}")"

echo "GitHub API HTTP Status: $HTTP_CODE"
if [ "$HTTP_CODE" = "204" ]; then
  echo "সফল! প্রোটোটাইপ ট্রেনিং (minutes=15, rounds=1) GitHub Actions-এ চালু হয়েছে।"
  sleep 2
  curl -s \
    -H "Accept: application/vnd.github+json" \
    -H "Authorization: Bearer ${GH_TOKEN}" \
    -H "X-GitHub-Api-Version: 2022-11-28" \
    "https://api.github.com/repos/${GH_USER}/${REPO_NAME}/actions/runs?per_page=3" | head -c 1500
  echo ""
else
  echo "API Response:"
  cat /tmp/gh_dispatch_resp.txt || true
  echo ""
fi
