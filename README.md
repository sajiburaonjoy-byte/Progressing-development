# voicelab — own text->speech model, NumPy only, CPU, resumable

Pipeline: text -> fixed Bengali vocab -> conv encoder -> duration predictor -> length regulator
-> style-conditioned conv decoder -> log-mel -> phase-locked harmonic+noise vocoder (explicit F0 contour) -> wav.
Griffin-Lim has been removed from the project.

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


## Stage 1 — voice-only sound learning (no text, no music)

Stage 1 first learns sound units from clean speaker-only recordings. It does not train on transcripts or text, and it does not train the music/situation classifier in this stage. Folders marked `.situation` are excluded from the voice-only dataset.

- **Who is who lives in one file: `data/roles.json`.** Currently: training + reference voices `speaker2` (female) and `speaker3` (male);
  unseen speaker `speaker4` (male, never trained on); not speakers at all (never read): `speaker1`, `speaker5`, `speaker6`
  (speech mixed with music/effects or edited). Change roles only in that file. Every run prints and saves them
  (`out/EXPERIMENT_ROLES.txt`, `out/RUN_INFO.json`).

Run:

    python -m voicelab.stage1 --audio data/audio --work work --out out --denoise 0 --roles data/roles.json

Integer PCM input is normalized before feature extraction; the Stage-1 cache version was
changed so features created under the earlier scaling bug are not reused.

The Stage-1 autoencoder learns a shared acoustic-unit representation. `out/acoustic_unit_matrices.npz`
contains token acoustic prototypes and token similarity; `out/acoustic_unit_report.json`
contains per-speaker unit-distribution similarity and transition matrices. `out/prosody_memory.npz`
and its JSON report preserve F0, voicing confidence, frame energy, spectral centroid,
spectral flatness, pitch movement, and per-unit prosody prototypes for future style conditioning.
A compact NumPy neural next-unit memory is saved as `work/ckpt/unit_memory_<generation>.npz`.
It predicts local unit sequences without text; sampled sequences are experimental sound patterns,
not yet intelligible speech. The current voice-only stage does not train a general music-vs-voice
classifier; that would require a separate, deliberately labelled non-vocal dataset.

For the owner-reference-voice playground, place a 16 kHz mono or decodable audio recording
at `data/reference_voice/reference.wav`. It is not added to the training speakers. The
renderer uses its measured spectral profile and its register (median F0) as an experimental
output carrier. This is not finished voice cloning; naturalness and identity fidelity must be
verified by listening to actual outputs.

Every checkpoint and cache file carries the pipeline generation (`voicelab/generation.py`, currently `g4-refvoice`). A training run only resumes checkpoints of the SAME generation; anything older is deleted before training starts, and `--fresh` forces a clean start. Checkpoint resume now also validates a content hash of the selected audio files, in addition to the speaker split; changed audio or an older checkpoint without a manifest requires a fresh `work/ckpt` directory. The neural
unit memory is rebuilt from the current codebook and current training-speaker split after
each Stage-1 run, so stale token IDs are not reused after codebook changes.

## Later stages — text and situation learning

Text/transcript alignment and Text-to-Speech training are deliberately deferred until the model has a more reliable audio representation and pre-text sound-generation behaviour. Music separation and environment/situation understanding are also separate later tasks; they are not part of this Stage-1 training objective.

## GitHub

Training starts only by hand (Actions → train → Run workflow). The workflow runs the quick checks, verifies that every selected speaker folder contains audio, restores the checkpoint branch, trains only on the selected voice folders, keeps the selected unseen speaker out of training, optionally uses `data/reference_voice/reference.wav` for experimental spectral-profile/phase-carrier samples (not verified voice identity transfer), saves the voice-only checkpoint, and uploads listening results. A push only runs `tests.yml`.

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
- Listening samples use light temporal log-mel smoothing, then the phase-locked vocoder (`voicelab/vocoder.py`). Voiced sound is a sum of harmonics whose phase is the integral of an explicit F0 contour, so there is no iterative phase search and no flutter from phase inconsistency.
- The female speaker's two FLAC segments are metadata-repaired and effect-cleaned conservatively using paired mid/side snippets. See `reports/speaker2_effect_cleanup_000.json` and `reports/speaker2_effect_cleanup_001.json` for the exact edits and skipped low-confidence events.

## Deferred audio-situation work

Music/effects understanding, separation, and noise reduction are intentionally outside the current voice-only Stage-1 objective. The `.situation` source folders remain in the repository for later experiments but are excluded from the voice-learning dataset. The audio-handler project remains separate.

## Stage 1 — pre-text acoustic learning

The voice-only Stage-1 run also builds two explicit memory artifacts from training
speakers only:

- `out/acoustic_unit_matrices.npz` and `out/acoustic_unit_report.json`: per-speaker
  acoustic-unit distributions, transition matrices, token acoustic prototypes, and
  token-to-token similarity. These are unlabeled acoustic similarities, not verified
  phoneme identities.
- `work/ckpt/unit_memory_<generation>.npz` and `out/unit_memory_report.json`: a small
  NumPy neural next-unit predictor. It learns local sequences of acoustic tokens and
  can sample token sequences without text. This is a pre-text sound-pattern prior, not
  yet a coherent speech-language model.

## Pitch, tone and the V6 method (replaces Griffin-Lim)

Speech pitch is treated as a continuous melody measured from a tonic: `Sa` = the speaker's median F0, and every voiced frame is a
signed number of semitones from Sa. Sargam names are descriptive labels only; pitch is never snapped to a scale.

- `voicelab/pitch.py`: NumPy F0 tracker (autocorrelation + dynamic programming); no external pitch library required.
- `voicelab/psola.py`: NumPy TD-PSOLA (re-pitch a real waveform, same length, same vocal-tract resonances).
- `voicelab/prosody_music.py`: the V6 experiment, tonic-relative pitch transfer. The reference voice's real waveform and resonances are
  the carrier; only the target's F0 melody is used (30 % of the register difference kept as gravity, contour gain 0.9). Uses Praat
  PSOLA (`praat-parselmouth`, listed in `requirements.txt`) and falls back to the NumPy backend if Praat cannot be installed; `backend="numpy"|"praat"|"auto"`.
- `voicelab/refvoice.py`: speaks model content in a reference voice using that voice's REAL recorded samples (unit selection over speaker-neutral mel frames, then time-mapped PSOLA at an explicit F0 contour). Used for every reference-voice sample and for `infer --reference-voice`. Because nothing is synthesized from a mel, the training speaker's formant movement cannot mix with the reference voice (the male+female hybrid heard with vocoder-based renders). Needs about 60-120 s of reference audio.
- `voicelab/vocoder.py`: harmonic + noise vocoder, now only the fallback when no reference voice is given (neutral listening copies). Needs an F0 contour: the source window's own contour, a
  V6-style transferred contour, or the tonic-relative unit pitch prototypes saved in `out/prosody_memory.npz`.

    python tests/test_vocoder.py

## The Stage-1 experiment in one picture

    unseen speaker (never trained on) --tone/style--> applied through --> reference voice (real recorded sounds of a training voice)
    training speakers: learn the sounds and tone      music/situation folders: never used as speakers

    python -m voicelab.stage1 --audio data/audio --work work --out out --denoise 0 \
      --roles data/roles.json

Read `out/EXPERIMENT_ROLES.txt`, `out/samples/READ_ME.txt` and `out/tone_report.json` first.

## Modules (voice cloning without keeping any voice)

| module | file | status |
|---|---|---|
| content units (speaker-neutral sounds) | `unitlab.py`, `stage1.py` | trained; speaker leak is measured every run |
| sentence-level sequence memory | `unit_memory.py` | trained; seen/unseen accuracy in `unit_memory_report.json` |
| tone / style model (melody from Sa, loudness) | `prosody_net.py`, `prosody_memory.py` | trained in stage 1 |
| reference voice (identity comes only from the reference recording) | `refvoice.py`, `prosody_music.py`, `psola.py`, `pitch.py` | non-neural renderer |
| music/instrument guard | `musicguard.py` | used for training windows, reference bank, samples |
| Bengali text front-end, sentences | `bntext.py`, `text.py` | for the reading stage |
| objective evaluation | `evalmetrics.py` | `out/eval_report.json` |
| provenance / disclosure | `provenance.py` | `samples/PROVENANCE.json` |
| neural waveform generator | - | missing (needs GPU-scale training); later |
| reading (text + speech) | `model.py`, `train.py`, `align.py` | after stage 1 succeeds |
