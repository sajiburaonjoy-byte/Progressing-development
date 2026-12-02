#!/data/data/com.termux/files/usr/bin/bash
# Termux: start the GitHub training, wait for it, download the results to the phone's Download folder.
#   bash ~/run.sh test   -> 1 short run (15 min, 300 utterances): checks that everything works
#   bash ~/run.sh full   -> 4 runs in a row by themselves (4 x 110 min, budget 500)
#   bash ~/run.sh get    -> only download the newest results (model + report + samples)
OWNER=sajiburaonjoy-byte; REPO=Voice-lab; API=https://api.github.com/repos/$OWNER/$REPO
MODE=${1:-test}
case $MODE in
  test) INPUTS='{"minutes":"15","fleurs_utts":"300","rounds":"1"}' ;;
  full) INPUTS='{"minutes":"110","fleurs_utts":"1000","rounds":"4","budget":"500"}' ;;
  get)  INPUTS='' ;;
  *) echo "usage: bash ~/run.sh test|full|get"; exit 1 ;;
esac
# token: reuse the one stored by git (credential.helper store), otherwise ask once (never saved by this script)
TOKEN=$(sed -n 's#^https://[^:]*:\([^@]*\)@github.com.*#\1#p' ~/.git-credentials 2>/dev/null | head -1)
if [ -z "$TOKEN" ]; then read -r -s -p "GitHub token (paste, hidden): " TOKEN; echo; fi
H=(-H "Authorization: Bearer $TOKEN" -H "Accept: application/vnd.github+json")
[ -d ~/storage/downloads ] || { termux-setup-storage; sleep 8; }
OUT=~/storage/downloads; STAMP=$(date +%Y%m%d_%H%M)
termux-wake-lock 2>/dev/null
newest_run() { curl -s "${H[@]}" "$API/actions/workflows/train.yml/runs?per_page=1" | grep -o '"id": *[0-9]*' | head -1 | grep -o '[0-9]*'; }
field() { curl -s "${H[@]}" "$API/actions/runs/$1" | grep -m1 "\"$2\":" | sed 's/.*: *"\{0,1\}\([^",]*\).*/\1/'; }

if [ "$MODE" != get ]; then
  LAST=$(newest_run)
  CODE=$(curl -s -o /tmp/dispatch.txt -w "%{http_code}" -X POST "${H[@]}" "$API/actions/workflows/train.yml/dispatches" -d "{\"ref\":\"main\",\"inputs\":$INPUTS}")
  if [ "$CODE" != 204 ]; then
    echo "start failed (HTTP $CODE): $(cat /tmp/dispatch.txt)"
    echo "404 = workflow not pushed yet or the token lacks the 'workflow' permission; 422 = wrong input"
    termux-wake-unlock 2>/dev/null; exit 1
  fi
  echo "training started ($MODE)."
  RUN=""; for i in 1 2 3 4 5 6 7 8; do sleep 8; N=$(newest_run); [ -n "$N" ] && [ "$N" != "$LAST" ] && { RUN=$N; break; }; done
  [ -n "$RUN" ] || { echo "run not visible yet - open the Actions tab"; termux-wake-unlock 2>/dev/null; exit 1; }
  while :; do                                   # follow the run; a following round of the chain is picked up automatically
    ST=$(field "$RUN" status)
    while [ "$ST" != completed ]; do echo "$(date +%H:%M) run $RUN: $ST"; sleep 90; ST=$(field "$RUN" status); done
    CON=$(field "$RUN" conclusion); echo "run $RUN finished: $CON"
    [ "$CON" = success ] || { echo "stopped: look at the log in the Actions tab"; break; }
    sleep 45; N=$(newest_run)
    if [ -n "$N" ] && [ "$N" != "$RUN" ]; then RUN=$N; echo "next round: run $RUN"; else break; fi
  done
fi

echo "downloading results ..."
AID=$(curl -s "${H[@]}" "$API/actions/artifacts?name=voicelab-results&per_page=1" | grep -o '"id": *[0-9]*' | head -1 | grep -o '[0-9]*')
[ -n "$AID" ] && curl -sL "${H[@]}" -o "$OUT/voicelab-results_$STAMP.zip" "$API/actions/artifacts/$AID/zip" && echo "  $OUT/voicelab-results_$STAMP.zip (report + listening samples)"
cd ~/Voice-lab 2>/dev/null && git fetch -q "https://x-access-token:$TOKEN@github.com/$OWNER/$REPO.git" ckpt \
  && git archive --format=zip -o "$OUT/voicelab-ckpt_$STAMP.zip" FETCH_HEAD && echo "  $OUT/voicelab-ckpt_$STAMP.zip (model + cursor + transcripts)"
termux-wake-unlock 2>/dev/null
echo "Now send me these two zip files in the chat."
