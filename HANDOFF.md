# Revision 9 (generation g8-pauses): pause model, training starts on every push

1) Pause model (`voicelab/pause_net.py`): a dilated-convolution network over the speech units WITHOUT silences plus a style reference, predicting after each unit whether the speaker breaks and for how long (trained on the real pauses of the training voices; threshold chosen so the predicted break rate equals the real rate). `pause_net_report.json`: break rate, precision, recall, F1 against chance, pause-length correlation, on seen and unseen voices. Sample file 15 (`R-<name>_15_pauses_placed_by_model`): the words and real melody of file 12 but the source's pauses removed and the model's pauses put back.
Short real-data run (two training voices, 700 steps): seen voices F1 0.35 vs chance 0.04, pause-length correlation 0.35; UNSEEN voice F1 0.09 vs chance 0.06, length correlation about 0: the pause model, like the tone model, does not yet generalise to a new voice with two training voices. More voices (FLEURS) are the lever; to be checked on the real run.
2) Workflow: every push to main/master starts ONE fresh 110-minute training (defaults: 110 min, 96 units, 800 FLEURS utterances, fresh start, no chain); a newer push cancels a running one (concurrency group, cancel-in-progress). Manual runs with other inputs still work (Actions -> train -> Run workflow). About 18 pushes fit into the free 2000 minutes a month.
Fixed on the way: unit ids came as a (1, n) array in stage 1 samples.

# Revision 8 (generation g7-stylenet): measured weaknesses, style reference for the tone model

Measured on real recordings (female reference bank, male source windows): the rendered audio changes from frame to frame 0.99x as much as natural speech (the unseen speaker's own audio: 0.95x), so acoustic continuity of the reference-voice renderer is NOT a measured weakness; a spectral join cost was tried and gave no gain (default stays binary).
Tone: the measured-melody files (11, 12) follow the unseen speaker's melody (correlation 0.5-0.98 per window); the LEARNED tone model (file 13) is the weak part: unseen-speaker melody correlation 0.26 and 4.4 semitones mean error after a short CPU run on two training voices.
New: the tone model can take a style reference (style vector of another window of the same recording: pitch range and wobble, loudness range and wobble, voiced share, sound-change rate). prosody_net_report.json now compares with / without style reference on seen and unseen voices. Short real-data run: seen 0.65 vs 0.60 correlation, unseen 0.26 vs 0.26 (error 4.38 vs 4.52 semitones): small gain, the limit is the number of training voices, which FLEURS addresses (not yet verified on the real Hub).
Not done: pause/rate style, dynamic formants/breath, a neural waveform generator.

# Revision 7 (generation g6-fleursfix): FLEURS file discovery

First g5 run failed at the FLEURS fetch: HTTP 404 for the GUESSED path bn_in/train-00000-of-00001.parquet. The fetch now lists the repository files (main and refs/convert/parquet) and picks parquet shards or the tar.gz + tsv by what is really there; if neither exists it streams the official Google storage tarball (gender from the tsv, else from the pitch); if everything fails it prints every attempt and the Hub files that mention bn. In the workflow the fetch step is continue-on-error: the run then trains on the own recordings only, says so with a warning, writes out/FLEURS_STATUS.txt and RUN_INFO.json lists extra_training_voices_from_fleurs. The real Hub layout could not be checked from the build environment (no network); the tests use fake listings, a local tarball and local parquet.

# Revision 6 (generation g5-fleurs): FLEURS voices, sentence-level models, evaluation, provenance

Owner decision: use Hugging Face google/fleurs Bengali (many clean male and female voices, the owner has few female recordings). `data/roles.json` -> `extra_train_roots: ["data/_stream"]`: every FLEURS pseudo-speaker (`fleurs_m*`, `fleurs_f*`) is an extra TRAINING voice, never a reference or the unseen voice. Workflow input `fleurs_utts` (default 800) fetches the next shard before training and moves the cursor only after training worked; the cursor (`work/fleurs`) is saved with the checkpoint (branch ckpt-g4). The fetch step needs network and optionally the repository secret `HF_TOKEN`; it was only tested with the offline fake source (tests/test_fleurs.py).
New modules: `bntext.py` (Bengali numbers/money to spoken words, sentence splitter; used by `text.normalize`), `prosody_net.py` (dilated-convolution model over a whole sentence of sound units: tonic-relative melody, voicing, loudness; used for sample file 13 and reported in `prosody_net_report.json` against the per-unit-average baseline), `evalmetrics.py` (`eval_report.json`: closer to reference than source, envelope-only gender probe on the outputs, melody and loudness correlation with the unseen speaker, music-like share), `provenance.py` (`samples/PROVENANCE.json` hashes + AI-generated notice; `infer` writes a sidecar per file).
Sequence memory is bigger (context 16, dim 32, hidden 192, 3000 steps) and the first fix to the sequence gap; the report lists seen/unseen next-unit accuracy. Unreadable or empty audio files are skipped instead of stopping a run.
Honest status: all of this is unit-tested and ran end to end on the real recordings in a short CPU run; none of it is validated by a long run or by listening yet. Mini run (400 encoder steps, 300 prosody steps): prosody net melody correlation on the unseen speaker 0.24 vs 0.16 for the per-unit-average baseline.
Still missing for text -> speech: a neural waveform generator (the renderer is non-neural, built from the reference recording) and reading (text + speech) training; both are later stages.

# Revision 5: music guard, vocal-tract adjustment (after the first real g4 run)

First real g4 run (fresh start, 334k steps): the reference-voice outputs work; the "radio station" samples came from the UNSEEN speaker's own audio: speaker4's last 7 s are an outro jingle, windows W1/W3 contained it, its bass note was tracked as speaker F0 and its frames were matched as speech.
Findings in that run: training error plateaued at about 0.27 after ~120k steps; unseen speaker error 0.38 vs 0.27 on seen voices (no-information baseline 0.67); speaker leak 33 %; model-predicted melody correlates 0.06-0.10 with the real melody on clean speech windows.
Changes: `voicelab/musicguard.py` (sustained-partial detector, music stretches >= 1.5 s) is applied to (a) every training/validation window (>10 % music frames: dropped), (b) the reference bank (those frames cannot be selected, their pitch marks are not used) and (c) reference-clip choice. Logged as "music guard: <speaker>: x %".
File 12 now adjusts the unseen speaker's sounds to the reference voice's vocal-tract size from the two median pitches (`refvoice.warp_from_pitch`, exponent 0.35, clipped 0.85-1.25); file 14 is the same without the adjustment, for A/B listening. A long-term-spectrum estimator was tried and rejected (it follows the microphone colour).
Recommendation after this revision: more clean speakers (at least 4-6, both genders) before another long run; more minutes on the same two speakers will not help (plateau).

# Revision 4: fresh start guaranteed, nothing old can be resumed

`voicelab/generation.py` (generation `g4-refvoice`): checkpoint and cache names contain the generation; `stage1` deletes everything in `work/` that was written by another generation (or by none) before training, and `--fresh` forces a clean start.
Workflow: the checkpoint branch is now `ckpt-g4` (the old `ckpt` branch is never read). Input `fresh_start` (default `true`) starts round 1 from scratch; the chained next rounds pass `fresh_start=false` and continue only from `ckpt-g4`.
All code improvements (V6, refvoice, vocoder, experiment roles, clear sample names) stay; only the learned model and cached features restart.

# Revision 3: the experiment as the owner defined it (clear roles, clear file names)

Owner's concept (restated): clean single-speaker audio only; music/situation audio is never a speaker. Training speakers learn tone/style; one speaker is never trained on (unseen) and only tested.
Reference voices are real training voices (one male, the female). The unseen speaker's tone/style (melody, Sa-relative pitch) is applied THROUGH the reference voice, and the sounds come from the reference voice itself.
Changes: `stage1` prints and saves `out/EXPERIMENT_ROLES.txt` (training / unseen / reference / excluded folders). `--reference-speaker speaker2 speaker3` cuts 90 s reference clips from training speakers (workflow input `reference_speakers`, default `speaker2 speaker3`); `--reference-voice` accepts several files.
Samples are only: `00_unseen_original`, and per reference voice `10_reference_original`, `11_reference_sounds_with_unseen_tone` (V6), `12_unseen_words_in_reference_voice`, `13_unseen_words_tone_predicted_by_model`. The random/invented sequences are behind `--extra-samples` and named `extra_*`. `samples/READ_ME.txt` explains each name.
`out/tone_report.json` states how well the trained model predicts the unseen speaker's melody from the sounds alone. Mini run: correlation 0.00 (unit identity alone carries no usable tone). So the tone you hear in 11 and 12 is the measured melody (as in V6), not something the model learned yet: a learned tone predictor is the open gap.

# Revision 2: reference voice from real samples (after listening feedback)

Listening feedback on revision 1: samples 4, 6 and 7 still sounded like a better Griffin-Lim, with the male and female voice heard together and less clear than the V6 test file.
Analysis: the V6 test file is a real recorded waveform of ONE speaker (PSOLA), while samples 4-6 were rendered from a decoded 64-band mel. The decoded mel keeps the training speaker's
formant movement; adding the reference's average envelope to it produced a hybrid of two vocal tracts, and any vocoder invents the fine waveform detail itself.
Change: `voicelab/refvoice.py` now builds the output only from the reference recording (unit selection + time-mapped PSOLA). Content = the model's speaker-neutral mel, melody = tonic-relative contour (V6 rule),
timbre/breath/detail = the reference speaker's own samples. Samples 4-6 use it whenever `--reference-voice` is given; sample 7 stays as the pure V6 baseline (reference's own speech with the source melody).
Fixed on the way: a PSOLA bug that treated voiced cycles shorter than 8 ms (female voices) as unvoiced when a time map was used.
Still to listen to: content clarity depends on the unit encoder (recon L1 about 0.35) and on 60-120 s of reference audio.

# Revision 1: V6 merge (Griffin-Lim removed)

What changed:

- Griffin-Lim and Fast Griffin-Lim are deleted (`audio.fgla`, `audio.griffin_lim`, the phase-carrier code in `stage1.py`, `experiments/vocoder_lab*.py`).
- New `voicelab/vocoder.py` (phase-locked harmonic + noise vocoder, cepstrally smoothed envelope so the source's old pitch cannot leak, two non-iterative envelope-matching passes), `voicelab/pitch.py`, `voicelab/psola.py`.
- `voicelab/prosody_music.py` is the supplied V6 module with a NumPy fallback backend, so it also runs where Praat cannot be installed.
- `prosody_memory.npz` now also stores tonic-relative unit pitch prototypes (`unit_tonic_relative_semitones`, `unit_voiced_ratio`, `speaker_tonic_hz`). Generated unit-sequence samples use them as their pitch contour.
- `stage1.samples` writes: 1 original, 2 cleaned input, 3 repeated by model (source's own contour), 4 reference-profile carrier (V6 rule on the source melody), 5 autonomous units, 6 neural memory, 7 V6 PSOLA sample (reference real waveform + source melody; only with a reference voice).
- `infer.synthesize` takes `pitch_wav` (tonic-relative melody applied at the chosen register) instead of `gl_iters`.
- Data: `data/audio` now holds speakers 1-3 (training), 5-6 (`.situation`, excluded) and the former speaker4 recording under `speaker_validation/` (held out). `speaker4/` stays empty for the next training voice.

Not done in this revision (unchanged gaps): the sequence/neural-memory gap (next-unit accuracy 6.7 % seen / 3.5 % unseen in the mini validation), and rhythm/pause/intensity transfer. A trained text model still predicts mel only; its pitch comes from `pitch_wav` or a default contour, so pitch prediction by the model itself is a later stage. Listening validation is still required.

# Audio Handler AI — Handoff

## Delivery status

This revision completes the R4 classifier-training work specified in `chatgpt_prompt_audio_handler.md`. It retains the earlier R1–R3 implementation and adds running-frequency positive weights, 100-step learning-rate warm-up, resumable optimizer/model state, TSV logging, validation evaluation every 500 steps, and overlap-aware chunked inference. It does **not** claim that the full R1–R10 task or Section 9 acceptance targets are complete. The extractor remains a stereo-mask baseline rather than the specified trainable mask network; editor, catalog, workflow, and full acceptance-evaluation requirements remain incomplete. A newly initialized classifier is not production-ready.

## Commands

Run from the repository root after installing `requirements.txt` and `ffmpeg`:

```sh
python -m voicelab.handler extract SRC DST
python -m voicelab.handler train --data data/handler --work work --minutes 60 --target classifier --seed 0
python -m voicelab.handler analyze PATH --out out/handler
python -m voicelab.handler edit PATH --out out/edited.flac --policy trim --residual-max 0.35
python -m voicelab.handler edit PATH --out out/edited.flac --edl manual.json --policy keep
python -m voicelab.handler extract-voice IN OUT.flac --refine-phase 0
python -m voicelab.handler catalog PATH --out out/handler
python -m voicelab.handler eval --work work --out out/handler
```

`PATH` can be a file or directory. `extract` uses `ffprobe` for channel count, writes 16 kHz FLAC mid files and `.side.flac` sidecars for stereo sources, and records completed inputs in `DST/.done`. `stage1.list_files` ignores sidecars. `ingest` now delegates conversion to the same extractor while retaining its `--seg` option.

## Owner workflow

Raw material is handed to Claude in the chat; Claude converts, edits and places it in `data/audio/<speaker>/` (clean voices) or `data/handler/{voices,music,noise,effects}/` (handler training data) and returns the updated project zip, which the owner pushes with his own GitHub tool. The Termux script was removed on request. Heavy training runs on GitHub Actions: dispatch `handler.yml` with `mode=train`.

## First-run training

```sh
python -m voicelab.handler train --data data/handler --work work --minutes 60 --target classifier --seed 0
python -m voicelab.handler eval --work work --out out/handler
```

The `--minutes` value budgets classifier training. Each batch contains 16 deterministic eight-second samples. The learning rate increases linearly from `1e-5` to `1e-3` over the first 100 optimizer steps, then remains at `1e-3`; Adam uses global gradient clipping at 1.0. Per-class positive weights are derived from the running positive-frame frequencies and saved in the checkpoint. The trainer evaluates 32 deterministic validation samples every 500 steps and writes step, elapsed time, loss, learning rate, running frequencies, and evaluation JSON to `work/handler/classifier.tsv`. Validation source files are selected using the frozen assignments in `work/handler/state.json`; procedural sources provide a deterministic validation fallback when no validation audio files exist. Checkpoints include model parameters, Adam moments/step, and class-frequency state. `hard_negatives.json` and `feedback.json` remain training-only reviewed windows. A short smoke run verified checkpoint/log creation but is not a meaningful training run; no full-duration training benchmark or acceptance result is claimed. Extractor training is not implemented in this revision.

## Files changed or added

- Modified: `README.md`
- Modified: `voicelab/nn.py` — dilated `conv1d`, `sigmoid`, `bce_with_logits`
- Modified: `voicelab/stage1.py` — excludes `.side.flac` files from Stage 1
- Modified: `voicelab/ingest.py` — delegates extraction to the handler
- Added: `voicelab/handler/__init__.py`
- Added/expanded: `voicelab/handler/synth.py` — deterministic scenario mixture generation, procedural voice/music/noise/effect fallbacks, optional owner-source sampling, SNR/gain randomization, stereo side generation, component-derived multi-label targets, frozen source-path split state, hard-negative injection, and owner-feedback windows
- Modified: `voicelab/handler/cli.py` — classifier training uses frozen train/validation source roles, running-frequency positive weights, 100-step warm-up, TSV logging, and 500-step validation evaluation
- Modified: `voicelab/handler/synth.py` — deterministic source selection can be restricted to the frozen train or validation role
- Modified: `voicelab/handler/classifier.py` — six-block 505,348-parameter classifier, overlap-aware chunk inference, 128-dimensional penultimate activations, and optimizer/extra-state checkpoint persistence
- Modified: `tests/test_handler.py` — chunked inference equivalence, penultimate feature shape, and checkpoint state restoration
- Added: `voicelab/handler/extractor.py`
- Added: `voicelab/handler/edit.py`
- Added: `voicelab/handler/catalog.py`
- Added: `voicelab/handler/__main__.py`
- Modified: `voicelab/handler/feats.py` — bounded 30-second chunk processing, global per-file feature normalization, exact chunk-boundary flux continuity, side-length validation
- Modified: `voicelab/handler/cli.py` — honors the existing `ingest --seg` duration and closes `.done` files safely
- Added: `tests/test_handler.py` — chunk consistency, stereo sidecar/segment extraction, hard-negative and feedback-window sampling, optional 20-minute RSS check
- Added: `.github/workflows/handler.yml`
- Added: `HANDOFF.md`

`tests/fixtures/speaker1_effects.json` and `.github/workflows/train.yml` were not modified.

## Verification performed

| Check | Result |
|---|---|
| `python tests/test_handler.py` | PASS — 11 regular tests; 1 slow RSS test skipped by default |
| `python tests/test_clean.py` | PASS — existing denoiser checks |
| `python tests/test_all.py` | PASS — all existing project tests |
| One-step CLI training smoke (`--minutes 0.02`) | PASS — wrote classifier checkpoint, optimizer state, class-frequency state, and TSV log; this is not a model-quality evaluation |
| Classifier parameter count | 505,348 parameters |
| Classifier chunked inference | PASS — 2,200-frame output matches unchunked inference within 1e-5; penultimate output is 128 dimensions |
| Classifier checkpoint resume state | PASS — model step, Adam state, and saved positive weights restored |
| Dilated convolution numeric gradient | worst relative error `3.47e-11` |
| Sigmoid numeric gradient | worst relative error `5.47e-11` |
| BCE-with-logits numeric gradient | worst relative error `3.41e-11` |
| Feature output width | PASS — 85 dimensions |
| Chunked vs. unchunked feature consistency | PASS — max difference across chunk sizes below 1e-4 |
| Legacy feature parity | PASS — max absolute difference 3.58e-7 on 4-second stereo test |
| 20-minute feature memory test (`VOICELAB_SLOW=1`) | PASS — 75,001 × 85; peak RSS 737.2 MB; 13.04 s |
| Stereo extraction with 1-second segments and `.done` skip | PASS — matching mid/side sample counts; repeated extract skipped |
| Procedural sample determinism | PASS — deterministic audio and frame labels for fixed `(seed, index)` |
| Owner audio source sampling | PASS — WAV voice source discovered and sampled from `data/handler/voices/` |
| Split state | PASS — source-path assignments persist; new files can provide a validation member without changing existing assignments |
| Hard-negative and owner-feedback sampling | PASS — clean-speech hard negatives and all five feedback labels use real source windows; reviewed frames receive weight 3 |
| `python tests/test_clean.py` | PASS — existing denoiser checks |
| Python compile check | PASS |
| FFmpeg synthetic stereo/mono extraction | PASS — stereo mid and side both 16,000 samples; mono source had no sidecar |
| Existing `python tests/test_all.py` | PASS — all tests passed |
| `python tests/test_stage1.py` | TIMEOUT — exceeded 300 s in this environment; no test failure result was obtained |
| 20-minute peak RSS test | PASS — see measured result above |
| Real recording fixture | Not run; `VOICELAB_SPEAKER1_VIDEO` was not supplied |
| Full synthetic end-to-end training/acceptance | Not run |

## Section 9 acceptance targets

No held-out trained evaluation was completed. Values below are therefore **not measured**, not passes.

| Target | Measured value | Status |
|---|---:|---|
| Classifier F1, speech/music/effect with side ≥ 0.93 | Not measured | NOT VERIFIED |
| Classifier speech segment recall ≥ 0.99 | Not measured | NOT VERIFIED |
| Classifier F1 without side ≥ 0.85 | Not measured | NOT VERIFIED |
| Extractor SI-SDR improvement at 0 dB SNR ≥ +8 dB | Not measured | NOT VERIFIED |
| Extractor SI-SDR improvement at −5 dB SNR ≥ +5 dB | Not measured | NOT VERIFIED |
| Clean-input extractor SI-SDR ≥ 30 dB | Not measured | NOT VERIFIED |
| Pure-effect residual ≤ −20 dB | Not measured | NOT VERIFIED |
| Overlap speech SI-SDR ≥ 10 dB or unresolved flag | Not measured | NOT VERIFIED |
| Speech recall outside unresolved regions ≥ 99.5% | Not measured | NOT VERIFIED |

## Known limitations and conservative decisions

- `frame_features` now processes STFT and time-domain windows in 30-second chunks. On a 20-minute zero-valued 16 kHz input it returned 75,001 × 85 features in 13.04 s with measured peak RSS 737.2 MB in this runtime. A comparison against the prior full-array feature implementation on a 4-second stereo-noise sample had maximum absolute difference 3.58e-7. Requesting `return_stft=True` intentionally concatenates and returns full STFT arrays, so that optional diagnostic mode uses memory proportional to file length.
- The classifier implements the specified six dilated residual blocks and has 505,348 parameters. Training consumes synthetic, hard-negative, and owner-feedback windows, uses frozen train/validation source roles, running-frequency positive weights, 100-step warm-up, Adam with clip 1.0, resumable optimizer state, TSV logging, and 32-sample validation evaluation every 500 steps. Chunked inference uses 2,048-frame windows with 128-frame overlap and exposes the 128-dimensional penultimate activations. Only a short smoke run was performed; no 500-step validation cycle or full training run was measured. `speech_frame_recall` in classifier validation is frame-level classifier recall, not the R8 sample-level edited-output speech segment recall.
- The synthetic generator now covers the requested scenario probabilities, seeded SNR/global-gain variation, mono/slight-stereo/no-side speech modes, independently variable foreign stereo width, component-derived frame labels, procedural fallbacks, and optional owner-file sampling. Source split assignments are persisted by absolute-path MD5. Hard-negative injection from `hard_negatives.json` and feedback-window weighting from `feedback.json` are implemented; held-out validation metrics are still not implemented. The procedural voice/music/effect sources are training fallbacks, not substitutes for real owner recordings.
- The extractor currently uses the stereo mid/side mask only. Mono separation from music/effects, a trainable mask network, phase refinement, and SI-SDR training/evaluation are not implemented.
- Editing is conservative but does not yet implement the full hysteresis state decoder, residual re-classification, sample-accurate time map, all fade/cross-fade rules, tail trim, review excerpts, or the complete manual-EDL equivalence test. `trim` treats overlap regions conservatively; it is not a quality guarantee.
- Catalog output is a basic per-file summary. Pairwise same-speaker profile outlier detection and the persistent effect fingerprint library are not implemented.
- The workflow is a first integration version. Per-item `accept` allow-lists, complete prepare outputs/review artifacts, and exhaustive checkpoint state management need further work. The current standalone `eval` command reports a baseline placeholder rather than the full Section 9 metric suite; classifier validation metrics are emitted by `train` every 500 steps.
- No gain normalization is intentionally applied to extracted PCM before FLAC encoding. The source recordings in `data/audio` are not rewritten by the handler workflow except during explicit `accept`.
- Where the prompt specified behavior but the current project offered no implementation pattern, the implementation favors preserving original audio and reporting unverified behavior rather than claiming a successful separation.

## Emulation check (added by Claude)

`voicelab/handler/emulate.py`: a stage-1 `UnitAE` trained only on clean speech re-creates every input frame as speech; the per-frame residual (input vs emulation) marks foreign sound. Ranked per file, no fixed threshold; reported as AUC.
Measured with an emulator trained 4.3 min on speaker1 (11.4k steps, K=96, clean-speech error 0.26 vs 0.77 baseline), scripts in `tools/eval_emulation_*.py` (paths inside point to the author's sandbox; adjust):
- synthetic mixtures (speaker1 + procedural sources), AUC at foreign level +10/+5/0/-5 dB relative to speech: music 0.70/0.78/0.86/0.92, effect 0.83/0.94/0.97/0.99, noise 0.57/0.62/0.65/0.72 (low for noise is wanted, the denoiser handles noise).
- real video (first 600 s): pure-effect frames (0.05-3.2 s, 191.34-191.62 s) vs speech elsewhere AUC 0.957; 79 % of pure-effect frames above the speech 99th percentile.
- overlap zones NOT detected: 3.2-3.55 s only 9 % of frames above the speech 99th percentile, 191.62-192.10 s 0 %.

## Native C++ core (added by Claude)

`voicelab/native/core.cpp` + `voicelab/native/__init__.py` (ctypes, compiled on first use with g++ -O3, no fast-math): bit-exact PCM16 WAV read/write and a streaming log-mel front end (any chunk sizes give identical frames, max difference to `audio.log_mel` 2.3e-7). Test: `python tests/test_native.py`. Speed for 40 s of audio: NumPy 38 ms, C++ 45 ms (NumPy's FFT is already native code, so no speed gain for this stage). Benefits: runs without Python/NumPy (useful on the phone), constant memory, deterministic. Not yet ported: model inference, residual computation.

## Room reverb (added by Claude)

`preprocess.dereverb(y, rt60=0.6, strength=1.0, gmin=0.15)`: late-reverb suppression (exponential-decay model). Measured on speaker1 convolved with a synthetic room (RT60 0.7 s): tail 240 ms after a speech offset -25.4 -> -30.5 dB (dry reference -42.6 dB), spectral distance to the dry signal only 0.529 -> 0.505. On already-dry speech it changes the signal (spectral distance 0.31 to the original), so it is NOT applied automatically; offered as an optional listening copy. Room tail measured after speech offsets (median level re the speech, 50 ms / 240 ms): speaker1 -30.7 / -42.2 dB, speaker2 -14.8 / -24.8 dB.

## FLEURS streaming + workflow (added by Claude)

- `voicelab/fleurs.py`: shard fetch (range reads, retry, disk fallback), pseudo-speakers (gender + k-means on the spectral-envelope signature, frozen), cursor with `commit` after successful training, transcript manifest. Test: `tests/test_fleurs.py` (fake source, no network).
- `stage1 --audio` now accepts several folders.
- `train.yml`: manual start only (the old push trigger would have started a 300-minute run), minutes guard 10..160, quick tests only, FLEURS fetch/commit steps, cursor + manifest saved to `ckpt`. `tests.yml`: quick tests on push.
- NOT verified here (sandbox has no internet and no pyarrow): `ParquetSource` against the real Hub file (row-group sizes, range reads), real run time per shard, real FLEURS audio. First real run: use `fleurs_utts=300`, `minutes=15` and read the log before spending the big runs.
- r11: `train.yml` inputs `rounds` (1..5) and `budget`: a successful run starts the next one with `gh workflow run` (GITHUB_TOKEN may start workflow_dispatch runs; needs `actions: write`). Not verified on GitHub yet. `tools/termux_run.sh` starts/follows/downloads via the REST API; its JSON parsing was checked on sample JSON only.

## Stage-1 model upgrade and data fix (added by Claude, after the first FLEURS training)

Data fix: `fleurs.fetch` now gives every utterance a unique file name (`uid`), so recordings that share an FLEURS `id` are all kept and stay paired with their own text (the previous fix skipped the second one: 3006 utterances became 1482, and an earlier duplicate could pair a text with the other recording's audio). Regression test in `tests/test_fleurs.py` (fails on the previous version).

First real training (23.5 min incl. preparation, 28,852 steps, K=96, one unit per 16 ms): recon L1 train 0.347 / held-out seen voices 0.342 / UNSEEN voices 0.345 (baseline 0.78); units carry 5.2 % speaker information. The training curve is flat after ~10k steps (mean L1 5-10k: 0.367, 10-15k: 0.354, 15-20k: 0.357, 20-25k: 0.349, 25-29k: 0.353), so longer training of the same model would not help. Measured on that checkpoint: units change at 71 % of adjacent 16 ms frames, mean unit length 1.4 frames (23 ms), 74 % of units last a single frame; vocoder-only loss (original mel -> Griffin-Lim -> mel) 0.13 natural-log units, model error 0.52: the model, not the vocoder, limits clarity.

`UnitAE` now has (stage 1 CLI: `--levels`, `--smooth`, `--unit-stride`; defaults levels 4, unit-stride 4; checkpoint file name carries the setting, the old `unitae_s1_k96.npz` stays untouched, pass `--levels 1 --unit-stride 1` to continue it):
- residual levels: level 0 is the unit, further levels add detail (clarity);
- unit_stride: the unit lasts several frames (4 = 64 ms), detail levels stay at frame rate;
- smooth: optional smoothness term (weak effect on its own).
Comparison on speaker1 only, equal wall time (3.6 min), held-out error: 1 level 0.278; 2 levels 0.247; 4 levels 0.217; 4 levels + smooth 0.3 0.221 (unit changes 75 % -> 66 %); 4 levels + unit-stride 4 (chosen default) 0.258 with units that never last less than 64 ms. Tests: `tests/test_units.py`. Not measured: effect on FLEURS-scale data and on listening quality.

## Speaker 2 placed (added by Claude)

`data/audio/speaker2/speaker2_dereverb_000.flac` (376.8 s): male voice from the second video, music at 124.96-134.92 s and from 386.78 s to the end removed, room reverb reduced with `preprocess.dereverb(rt60=0.6, strength=1.4, gmin=0.1)` (chosen on measurements: tail 100 ms after a speech offset -17.2 -> -24.6 dB, dry reference speaker1 -28.2 dB; tail at 240 ms -24.8 -> -27.4 dB, dry reference -41.1 dB, so the late tail is only partly removed; on already-dry speaker1 the same setting changes the spectrum by LSD 0.385 and the level by -1.1 dB; frequency smoothing of the gain made it worse). Not loudness-normalised; a few samples clip (overshoot 1.011). Owner's decision: remove the reverb, then place.
Music clips from both videos are in `data/handler/music/`, jingle/effect clips from the first video in `data/handler/effects/`.

## Speaker 2 replaced by a female voice (added by Claude)

The male recording with room reverb was dropped from `data/audio/speaker2/`; speaker 2 is now the female voice of the "Learn English from scratch" video (`speaker2_female_000/001.flac`, 754.3 s, no clipping, no loudness change). Its music clips remain in `data/handler/music/`; the male video's music and the first video's jingles stay as music/effect samples; 24 effect-only pieces cut from the female video are in `data/handler/effects/video3_effect_*`.
Effect removal: `tools/auto_stereo_edit.py` (the voice is mono, effects are stereo, checked on this recording: side/mid median -86 dB for speech). 38 effect events of 0.12-0.9 s found, effect-only parts cut (10.8 s), frames that are periodic AND mono (speech, plus 120 ms around them) kept with the stereo mask. Measured on a simulation (clean speech + synthetic stereo effects, 6 events, 3 of them overlapping a word start): speech away from effects unchanged (SI-SDR > 100 dB), effect-only frames silenced (median -120 dB, 4 % of them above -50 dB), 4 % of the speech frames near an effect lost (~80 ms), SI-SDR of the near-effect frames 10th percentile 10.7 dB. Not measured on real tonal effects beyond spectrogram checks of 4 events (effect blobs removed, neighbouring words intact).
No continuous background music was found in this recording (no stationary harmonic section; stereo effects only); music that is mono and quiet under the voice cannot be detected by this method.

## Voice-only pre-text generation revision (2026-12-04)

This revision supersedes the earlier Stage-1 owner decision to train on music/situation mixtures and the earlier workflow setting that forced speakers 1-6 into training.

### Current objective

- Stage 1 is audio-only and voice-only. No transcript, text conditioning, music mixture, sound-effect mixture, situation classifier, or automatic denoising is used by the current training workflow.
- `voicelab.stage1.list_files()` excludes any speaker folder marked `.situation`; this removes the music/situation source folders from the current sound-learning dataset.
- GitHub workflow defaults for the next data addition: `speaker1`, `speaker2` (female voice), and `speaker3` are current training speakers; the forthcoming owner-supplied `speaker4` becomes a training speaker only after its audio is uploaded; the archived clean voice has been moved to `speaker_validation` and is completely held out for unseen-speaker validation. The current default workflow can train the three populated speakers now; add `speaker4` only after its new audio is supplied.
- `--denoise 0` leaves source audio unchanged for this phase. Noise cleanup is deferred to a later manual preparation pass.
- The voice-only model has a distinct `unitae_voiceonly_v3_...` checkpoint name. It cannot silently resume the previous mixed-situation Stage-1 checkpoint. A checkpoint also refuses to resume if its train/held-out speaker split differs.

### Pre-text sound generation

- Added `voicelab/sound_prior.py`: learns a smoothed unit-transition prior from sound-unit sequences produced by the trained Stage-1 codebook. It does not use transcripts or phoneme labels.
- After Stage-1 training, the workflow fits and saves `work/ckpt/sound_prior_voiceonly_v2.npz` and writes `out/sound_prior_report.json`.
- The listening renderer now emits a sampled autonomous sound-unit sequence in addition to ordinary input reconstruction.
- The prior is an initial sequence generator, not yet a learned linguistic language model. Whether its output sounds speech-like must be judged from the listening samples; the smoke test checks execution and file creation only.

### Owner reference voice

- Optional reference input path: `data/reference_voice/reference.wav` (a placeholder README is included; the owner's actual recording was not present in the supplied source archive).
- The reference audio is kept outside `data/audio/` and is never added to the training-speaker set.
- The renderer measures the reference speaker's stable spectral profile and median F0 (register); there is no phase initialization any more. It applies either a learned training-speaker sound pattern or a sampled autonomous sound-unit sequence to that carrier.
- Output labels: `4_reference_profile_carrier_experiment.wav` and `5_reference_profile_autonomous_experiment.wav`; these are experiments, not verified voice identity transfer.
- This is an experimental carrier-based voice rendering path, not verified high-fidelity voice cloning. Waveforms are rendered by the phase-locked harmonic+noise vocoder (Griffin-Lim removed). A clean owner recording is required before the actual reference-voice result can be evaluated.

### Source changes

- `voicelab/stage1.py`: `.situation` exclusion, explicit train/held-out split, separate v2 checkpoint, reference carrier, autonomous sound-prior integration.
- `voicelab/sound_prior.py`: new sound-unit transition prior and sequence sampler.
- `.github/workflows/train.yml`: no FLEURS fetch or music/situation training; voice-only split, denoising off, optional reference voice.
- `.github/workflows/tests.yml`: includes `tests/test_voice_only.py`.
- `tests/test_voice_only.py`: checks situation-folder exclusion, explicit unseen speaker isolation, sound prior, reference profile, and end-to-end CLI smoke synthesis.
- `README.md`: Stage-1 objective and workflow updated; previous music/situation Stage-1 instructions removed from the current workflow.

### Verification in this revision

| Check | Result |
|---|---|
| `python tests/test_all.py` | PASS |
| `python tests/test_clean.py` | PASS |
| `python tests/test_speech_music.py` | PASS (legacy module tests; not used by current Stage-1 workflow) |
| `python tests/test_voice_only.py` | PASS, including 3-step CLI smoke and reference-voice autonomous sample creation |
| `python tests/test_handler.py` | PASS (12 tests, 1 skipped) |
| `python tests/test_fleurs.py` | PASS (legacy fetch tests; FLEURS is not used by current Stage-1 workflow) |
| Workflow YAML parse | PASS |
| `python tests/test_stage1.py` | TIMEOUT in this environment; no pass/fail result |
| `python tests/test_separator.py` | TIMEOUT in this environment; no pass/fail result |

The 3-step smoke run verifies integration only. It is deliberately not presented as an audio-quality result or a successful long training run.


## V3 follow-up audit fixes

- GitHub workflow fallback now uses only the three currently populated training speakers; empty `speaker4` is not requested until supplied.
- Speaker sampling mass is balanced across speakers, not recordings.
- Train and held-out split validation now fails if a requested speaker has no eligible windows.
- Block split uses relative file paths for reproducibility across runner paths.
- Checkpoint resume verifies selected-audio SHA-256 manifest and speaker split.
- Unit sequence generation starts from a real training prefix; acoustic transition probabilities are exported row-normalized; prosody similarity is centered/scaled.
- Reference renders are explicitly experimental carrier outputs. Unseen-speaker samples are selected first.
