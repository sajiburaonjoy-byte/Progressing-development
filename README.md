# voicelab — own text->speech model, NumPy only, CPU, resumable

Pipeline: text -> fixed Bengali vocab -> conv encoder -> duration predictor -> length regulator
-> style-conditioned conv decoder -> log-mel -> Griffin-Lim -> wav.

Speaker identity embeddings are disabled. Multi-speaker training learns a shared output voice;
a reference WAV supplies only speaker-neutral style/tone (relative pitch movement, energy,
articulation and timing). The reference's stable spectral envelope is removed before style encoding.

    python -m voicelab.train --data DATA --ckpt CKPT --steps 500   # run N MORE steps; repeat any time
    python -m voicelab.infer --ckpt CKPT/latest.npz --text "..." --style-ref reference.wav --out out.wav
    python tests/test_all.py                                        # gradient check + exact-resume test

DATA = manifest.jsonl ({"id","text","wav","durs"?}) + wavs (16 kHz mono); run `data.prepare(DATA)` once.
`durs` = frames (16 ms) per character; if absent, a crude proportional alignment is used (placeholder).

## Alignment (needed for real recordings: nobody tells the model the time of each character)

    python -m voicelab.align --data DATA --ckpt CKPT --rounds 8 --steps 600

Flat start (proportional split) -> train -> model's per-token mel prototypes -> monotonic Viterbi DP
-> new durations (DATA/align.json) -> repeat. Watch `DP cost` fall and `boundaries moved` -> ~0.
On the synthetic corpus: boundary error 1.78 -> 0.65 frames (oracle floor 0.62).


## Stage 1 — audio only (hear and repeat sounds, no text)

    python -m voicelab.ingest VIDEOS data/audio          # video/audio -> 16 kHz mono FLAC pieces (needs ffmpeg)
    python -m voicelab.stage1 --audio data/audio --work work --out out --minutes 300

Sub-folder name = speaker. Training resumes automatically; each recording's stable spectral envelope is
normalised away before learning, while dynamic pitch/energy movement and timing remain. The default
single-level codebook and temporal latent smoothing reduce code flicker. `out/report.txt` reports
speaker leakage in the base units and held-out reconstruction; listening samples use a shared neutral
spectral baseline rather than restoring the source speaker's timbre.

## FLEURS Bengali (google/fleurs, bn_in) - fetched in shards, never all at once

    python -m voicelab.fleurs fetch --split train --n 1000 --out data/_stream --work work
    python -m voicelab.stage1 --audio data/audio data/_stream --work work --out out --minutes 110
    python -m voicelab.fleurs commit --work work --minutes-used 120      # cursor moves only after training worked

The Hub file is read row group by row group (range reads); the shard goes to the git-ignored scratch folder `data/_stream`
and disappears with the runner. Only the model, the cursor and the transcript manifest (a few MB) are saved to branch `ckpt`.
FLEURS has no speaker id: pseudo-speakers = gender + clustered voice signature (centroids frozen after the first shard), so
the "unseen voice" test means a held-out voice GROUP. Transcripts are stored in `work/fleurs/manifest.jsonl` for stages 2/3.
FLEURS bn_in is Bengali as spoken in India, read speech, CC-BY-4.0; add Bangladeshi voices (own recordings, videos) for the accent.

## GitHub

Training starts ONLY by hand (Actions -> train -> Run workflow; inputs: minutes 10..160, FLEURS utterances per run, units). It runs
the quick tests (~15 s), restores `ckpt`, fetches the next FLEURS shard, trains, advances the cursor, saves `ckpt` and uploads `out/`.
A push only runs `tests.yml` (about 1 minute). Plan for the free 2000 min/month: 4 runs x 110 min = about 440 min.


## Audio handler

The handler analyzes speech, music, effects and noise, extracts a vocal track, edits foreign events with an auditable EDL, and catalogs recordings.
Training mixtures use deterministic 8-second scenarios. When available, owner-provided sources in `data/handler/{voices,music,noise,effects}/` and clean sources in `data/audio/` are sampled; missing classes fall back to seeded procedural sources. Per-source split assignments are stored in `work/handler/state.json`.

    python -m voicelab.handler extract SRC DST
    python -m voicelab.handler train --data data/handler --work work --minutes 60
    python -m voicelab.handler analyze PATH --out out/handler
    python -m voicelab.handler edit PATH --out OUT.flac
    python -m voicelab.handler extract-voice IN OUT.flac
    python -m voicelab.handler catalog PATH --out out/handler
    python -m voicelab.handler eval --work work --out out/handler

### Owner-labelled handler training data

Optional training review files live under `work/handler/`:

- `hard_negatives.json`: a list of `{file, start, end}` entries identifying clean-speech regions that were incorrectly flagged. These are injected as clean-speech training windows with probability 0.1.
- `feedback.json`: a list of `{file, start, end, label}` entries, where `label` is `speech`, `music`, `effect`, `noise`, or `pause`. These reviewed regions are sampled as real labelled windows with probability 0.1 and loss weight 3.

Both files use source-file seconds for `start` and `end`. Keep each entry tied to the exact reviewed source file.

## Start and fetch from the phone (Termux)

`tools/termux_run.sh` (copy it to `~/run.sh`): `bash ~/run.sh test` = one short check run, `bash ~/run.sh full` = 4 chained runs
(the workflow starts each next round itself; inputs `rounds`, `budget`), `bash ~/run.sh get` = download the newest results
(`voicelab-results_*.zip` report + listening samples, `voicelab-ckpt_*.zip` model + cursor + transcripts) to the Download folder.

## Current style/tone and audio-cleanup safeguards

- Text-model training removes each utterance's stationary per-frequency spectral envelope before learning the acoustic target. The style reference is used for relative pitch/energy movement, articulation and speaking rate; stable speaker timbre is not a training target. Speaker-ID embeddings remain disabled.
- Stage 1 adds a small batch-level speaker-mean invariance penalty. The report still measures residual speaker leakage; identity-free behaviour is not assumed merely because speaker-ID embeddings are absent.
- Synthetic listening samples use light temporal log-mel smoothing and coherent Griffin-Lim phase initialization to reduce frame-to-frame flutter.
- The female speaker's two FLAC segments are metadata-repaired and effect-cleaned conservatively using paired mid/side snippets. See `reports/speaker2_effect_cleanup_000.json` and `reports/speaker2_effect_cleanup_001.json` for the exact edits and skipped low-confidence events.

## Speech over background music (stage 1)

Owner decision: the model should also learn the situation (background music, effects, room) of a recording, so real recordings with music
are trained AS THEY ARE (speaker5 = video 2, speaker6 = video 4; all four video speakers are male, all different). A folder that contains a
file named `.asis` skips the stage-1 denoise (speaker3..6 have one; the stationary-noise subtraction would eat the music). No separation or
extra filtering is applied. Optional extra: synthetic mixing, i.e. clean speakers + music as input with the clean speech as target
(off by default; useful if a later stage should hear speech through music while ignoring it):

    python -m voicelab.stage1 --audio data/audio --work work --out out --minutes 300 --music-prob 0.5 [--music-dir data/handler/music] [--music-snr 3 25]

With `--music-prob p`, a fraction p of the training windows get background music (real clips from `--music-dir`, procedural music as fallback;
speech-to-music 3..25 dB, new music/level every ~15 s, deterministic per file). The input carries the music, the target is the clean speech's
neutral log-mel, so the units must keep pitch movement, energy, articulation and timing and ignore the music. `out/report.txt` adds the
error with music next to the clean-input error. Speaker-ID embeddings stay disabled. Test: `python tests/test_speech_music.py`.

Extracted-audio tool: `python -m voicelab.handler extract SRC DST` (mid + side), `python tools/denoise_videos.py RAW OUT PREFIX --strength S`.

## Situations and effects (stage 1) and the optional separator

Owner decision: the model also learns studio effects, background music and the room, because nobody can know in what situation a user's own audio was recorded.
- Real recordings with music (speaker5, speaker6) are trained as they are; their folders carry `.asis` (no stage-1 denoise) and `.situation` (never used as a clean voice stem by the handler/separator).
- `--situation-prob P` (workflow input `situation`, default 0.3): a share P of the training windows get music and real sound-effect clips (`data/handler/effects`, procedural fallback) added; input = target = the whole mixture, so effects and music are learned too. `--music-prob` (clean-target variant) is still there but off.
- Optional separator for people who do want the voice without music/effects: `python -m voicelab.handler train --target separator --minutes 60` (workflow `audio-handler`, input `target`), then `python -m voicelab.handler separate FILE_OR_DIR OUT_DIR` writes `NAME.speech.flac` and `NAME.rest.flac` (speech + rest = the original). It refuses to run without a trained checkpoint. Quality is reported as SI-SDR improvement per scenario in `work/handler/separator.tsv` and the training result.
- `train.yml` now defaults to local audio only (`fleurs_utts` = 0) and counts its own minutes for chained rounds.

Owner decision: speakers 1-6 are all trained on, none is held out. `--train-speakers speaker1 ... speaker6` (set in `train.yml`) keeps them out of the unseen-voice test and frees any speaker an earlier run had held out. With no held-out speaker the report shows "UNSEEN voices (none)"; seen-voice held-out windows (other parts of the same recordings) are still reported. To get an unseen-voice test again, remove the flag or name fewer speakers.
