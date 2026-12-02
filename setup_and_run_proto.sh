#!/usr/bin/env bash
set -euo pipefail

clear

REPO_DIR="$HOME/Voice-lab"
RUNNER="$HOME/run.sh"

echo "=== 1. স্টোরেজ পারমিশন চেক ও সেটআপ ==="
if [ ! -d "$HOME/storage/downloads" ] || ! ls "$HOME/storage/downloads" >/dev/null 2>&1; then
  echo "Android স্টোরেজ পারমিশন পপ-আপ এলে 'Allow' চাপুন..."
  termux-setup-storage || true
  for i in 1 2 3 4 5 6 7 8 9 10; do
    if [ -d "$HOME/storage/downloads" ] && ls "$HOME/storage/downloads" >/dev/null 2>&1; then
      break
    fi
    sleep 2
  done
fi

if [ -d "$HOME/storage/downloads" ] && ls "$HOME/storage/downloads" >/dev/null 2>&1; then
  echo "স্টোরেজ পারমিশন সফলভাবে সক্রিয় হয়েছে: $HOME/storage/downloads"
else
  echo "সতর্কতা: স্টোরেজ পারমিশন পাওয়া যায়নি; বিকল্প ফোল্ডার $HOME/voicelab_downloads তৈরি করা হচ্ছে।"
  mkdir -p "$HOME/storage/downloads" "$HOME/voicelab_downloads"
fi

echo "=== 2. curl ও Runner যাচাই ==="
if ! command -v curl >/dev/null 2>&1; then
  pkg update -y && pkg install -y curl
fi

cd "$REPO_DIR"
cp "$REPO_DIR/tools/termux_run.sh" "$RUNNER"
chmod +x "$RUNNER"

echo "=== 3. প্রোটোটাইপ ট্রেনিং শুরু হচ্ছে (15 মিনিট) ==="
bash "$RUNNER" test
