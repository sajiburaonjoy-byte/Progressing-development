# voicelab — own text->speech model, NumPy only, CPU, resumable

Pipeline: text -> fixed Bengali vocab -> conv encoder -> duration predictor -> length regulator
-> conv decoder -> log-mel -> Griffin-Lim -> wav.

    python -m voicelab.train --data DATA --ckpt CKPT --steps 500   # run N MORE steps; repeat any time
    python -m voicelab.infer --ckpt CKPT/latest.npz --text "..." --out out.wav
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
    python -m voicelab.stage1 --audio data/audio --work work --out out --minutes 300 --n-mels 64

Sub-folder name = speaker. Training resumes automatically; `out/report.txt` shows the error on held-out audio of
voices seen in training and of UNSEEN voices (needs >= 4 speakers), plus listening samples (original vs repeated by
the model, plus a same-vocoder cleaned-input reference; up to 10 seconds per sample) in `out/samples/`.
`out/sample_metrics.json` compares each rendered model sample with its cleaned-input target and reports the
same-vocoder reference error separately, so acoustic-model loss can be distinguished from vocoder distortion.
These log-mel diagnostics are not perceptual MOS scores and should be interpreted alongside listening tests.

For the isolated Stage-1 resolution experiment, run the same held-out audio and training budget with `--n-mels 128` or `--n-mels 256`. The 64-bin baseline keeps its original checkpoint filename; 128/256 use separate checkpoint files and resolution-specific feature caches. Never change `--n-mels` when resuming a checkpoint. Compare the resulting `report.json`, `sample_metrics.json`, and listening samples. This is still Stage 1 audio-only learning; it does not begin phoneme or text training.

## FLEURS Bengali (google/fleurs, bn_in) - fetched in shards, never all at once

    python -m voicelab.fleurs fetch --split train --n 1400 --out data/_stream --work work
    python -m voicelab.fleurs validate --work work --audio-root data/_stream
    python -m voicelab.stage1 --audio data/audio data/_stream --work work --out out --minutes 110
    python -m voicelab.fleurs commit --work work --minutes-used 0 --audio-root data/_stream

The Hub parquet shard is downloaded to runner disk and processed in small batches; the normalized audio goes to the git-ignored
scratch folder `data/_stream` and disappears with the runner. Only the model, cursor and compact transcript/source manifest are saved
to branch `ckpt`. FLEURS gender metadata is not requested. Anonymous acoustic groups are made from voice signatures only and are
used only for balanced sampling and held-out evaluation, never as model inputs or voice identities. Each recording gets a unique
key from split, source index, row position and source ID, so repeated IDs cannot overwrite one another or mispair transcripts.
Before training and again before cursor commit, validation checks UID uniqueness, transcript presence, mono 16 kHz WAV format,
duration, SHA-256 and source-row locator. The manifest stores an ephemeral shard path plus the exact source file/revision/row locator
and checksum; later text stages must rehydrate the same recording and verify the checksum. Old pilot records without provable audio
pairing are preserved separately in `manifest_legacy_unverified.jsonl` and excluded from the verified manifest. Run
`python -m voicelab.fleurs migrate --work work` after restoring an older checkpoint; the workflow does this automatically.
Stage 1 does not read transcripts.
FLEURS bn_in is Bengali as spoken in India, read speech, CC-BY-4.0; add Bangladeshi voices (own recordings, videos) for the accent.

## GitHub

Training starts ONLY by hand (Actions -> train -> Run workflow; inputs: minutes 10..160, FLEURS utterances per run, units). It runs
the quick tests (~15 s), restores `ckpt`, fetches the next FLEURS shard, trains, advances the cursor, saves `ckpt` and uploads `out/`.
A push only runs `tests.yml` (about 1 minute). The prepared Stage-1 long run defaults to 4 chained runs × 110 minutes = 440 minutes of Stage-1 wall-time budget, with a 500-minute workflow guard. Each run requests at least 1,400 usable FLEURS utterances (whole parquet files may return more); after the source split is exhausted, the cursor starts a new epoch and reuses its recordings. Keep K=96 to resume the same checkpoint. The first pilot was owner-reported as 23:09 total workflow execution; `out/run_timing.json` now separates data preparation, optimization/checkpointing and evaluation time, and records workflow elapsed time before checkpoint saving.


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

### Vocoder reconstruction benchmark

Run a controlled CPU comparison on a 16 kHz mono WAV:

```bash
python experiments/vocoder_benchmark.py input.wav --out vocoder_benchmark
```

The output directory contains listening WAVs and `benchmark.json`. Lower log-spectral distance and spectral convergence indicate a closer spectral match to the input. `oracle_phase_*` variants are reference-only upper bounds because they require the original waveform phase; they are not valid inference methods. This benchmark is isolated from Stage-1 training and does not alter checkpoints.


### Stage-1 prototype run order

1. First run the established 64-bin baseline with the existing 64-bin checkpoint. Keep `units=96` and `n_mels=64` unchanged when continuing that checkpoint.
2. Do not select 128 or 256 merely to resume the 64-bin checkpoint: those are separate fresh experiments with independent checkpoints.
3. Compare 128/256 only as controlled experiments after the 64-bin prototype result is archived. Keep the audio corpus, FLEURS shard/split, training time, units, and evaluation sample set fixed when comparing resolutions. A changed FLEURS cursor means a changed training corpus and is not a clean resolution-only comparison.
4. This work remains Stage 1 audio-only prototype development. Stage 2 Bengali vowel/consonant learning and Stage 3 paired text/audio sentence and paragraph reading remain later stages.
