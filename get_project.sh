#!/usr/bin/env bash
set -euo pipefail

clear

REPO_DIR="$HOME/Voice-lab"
GH_USER="sajiburaonjoy-byte"
REPO_NAME="Voice-lab"

# শুধুমাত্র টোকেন ইনপুট নেওয়া হবে, ইউজারনেম নয়
read -r -s -p "শুধুমাত্র আপনার GitHub Personal Access Token পেস্ট করে Enter চাপুন: " GH_TOKEN
echo ""

if [ -z "$GH_TOKEN" ]; then
  echo "ত্রুটি: টোকেন ফাঁকা রাখা যাবে না!"
  exit 1
fi

# আগের অসম্পূর্ণ বা পুরোনো ফোল্ডার থাকলে পরিষ্কার করে নতুন করে শুরু করা
rm -rf "$REPO_DIR"

# সরাসরি ইউজারনেম ও টোকেন যুক্ত করে রিপোজিটরি ক্লোন করা
AUTH_URL="https://${GH_USER}:${GH_TOKEN}@github.com/${GH_USER}/${REPO_NAME}.git"
CLEAN_URL="https://github.com/${GH_USER}/${REPO_NAME}.git"

echo "=== গিটহাব থেকে প্রজেক্ট লোকালে আনা হচ্ছে ==="
git clone "$AUTH_URL" "$REPO_DIR"
cd "$REPO_DIR"

# নিরাপত্তার জন্য রিমোট ইউআরএল থেকে টোকেন সরিয়ে পরিষ্কার ইউআরএল সেট করা
git remote set-url origin "$CLEAN_URL"

# ভবিষ্যতে পুশ করার সুবিধার্থে গিট ক্রেডেনশিয়াল সেভ রাখা
git config --global credential.helper store
echo "https://${GH_USER}:${GH_TOKEN}@github.com" > ~/.git-credentials
chmod 600 ~/.git-credentials

echo ""
echo "=== সফলভাবে প্রজেক্ট লোকালে এসেছে! ==="
git remote -v
git -c core.pager=cat status -s

echo ""
echo "=== ত্রুটিপূর্ণ ফাইল (voicelab/fleurs.py) এর কোড দেখা হচ্ছে ==="
if [ -f "voicelab/fleurs.py" ]; then
  nl -ba voicelab/fleurs.py | sed -n '165,215p'
else
  ls -la voicelab/
fi
