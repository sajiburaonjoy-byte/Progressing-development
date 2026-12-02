#!/usr/bin/env bash
set -euo pipefail

REPO_DIR="$HOME/Voice-lab"
OUT_DIR="$HOME/storage/downloads"
STAMP="$(date +%Y%m%d_%H%M)"
ZIP_NAME="Voice-lab_fixed_${STAMP}.zip"

[ -d "$OUT_DIR" ] || mkdir -p "$OUT_DIR"

if [ ! -d "$REPO_DIR" ]; then
  echo "লোকাল প্রজেক্ট ($REPO_DIR) পাওয়া যায়নি।"
  exit 1
fi

if ! command -v zip >/dev/null 2>&1; then
  pkg update -y && pkg install -y zip
fi

cd "$REPO_DIR"
git -c core.pager=cat status -s || true
git -c core.pager=cat log -n 2 --oneline || true

# .git ও অস্থায়ী ফাইল বাদ দিয়ে সর্বশেষ ফিক্সড কোডবেসের জিপ তৈরি করে Download ফোল্ডারে রাখা
zip -rq "$OUT_DIR/$ZIP_NAME" . -x ".git/*" "*.pyc" "__pycache__/*"

if [ ! -s "$OUT_DIR/$ZIP_NAME" ]; then
  echo "ত্রুটি: জিপ ফাইল তৈরি করা যায়নি।"
  exit 1
fi

cd "$HOME"
rm -rf "$REPO_DIR"

clear
echo "সর্বশেষ ফিক্সড কোড জিপ সেভ হয়েছে: $OUT_DIR/$ZIP_NAME"
echo "লোকাল প্রজেক্ট ($REPO_DIR) সম্পূর্ণ ডিলিট করা হয়েছে।"
echo ""
ls -lh "$OUT_DIR"/voicelab-results_*.zip "$OUT_DIR"/voicelab-ckpt_*.zip "$OUT_DIR"/Voice-lab_fixed_*.zip 2>/dev/null || true
