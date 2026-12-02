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

## FLEURS streaming + workflow

- `voicelab/hfsource.py` downloads the selected Hub parquet shard to runner disk and yields records in small batches. `voicelab/fleurs.py` supports both this Hub source and a local ParquetSource, assigns anonymous acoustic groups without requesting gender metadata, and advances its cursor only after successful training.
- Each source recording receives a UID built from split, source index, row position and source ID. Audio and transcript are taken from the same source row. The manifest records the source file/revision/row locator, normalized-WAV SHA-256, and a temporary shard-relative path.
- A mandatory integrity gate runs after fetch and before Stage-1 training; commit repeats it before advancing the cursor. The gate checks unique UIDs, non-empty transcripts, mono 16 kHz WAV, duration, checksum and source locator.
- The first pilot's legacy manifest cannot prove exact audio/text pairing. `migrate` preserves those transcripts separately as `manifest_legacy_unverified.jsonl`, removes gender/group labels from those records, anonymizes old centroid keys and clears old gender-derived split labels from active state.
- `tests/test_fleurs.py` uses a deterministic fake source; it covers duplicate source IDs, audio/text identity, checksum tampering, legacy migration and repeated-epoch manifest deduplication. Real Hub retrieval and GitHub Actions dispatch still require an actual workflow run to verify.
- Training starts manually through Actions. `train.yml` keeps the model checkpoint and compact source manifest on the `ckpt` branch; source audio remains temporary on the runner. `tests.yml` runs the quick tests on push.
- The chained workflow uses `rounds` (1..5) and a cumulative minute guard. Automatic dispatch of subsequent workflow runs depends on GitHub Actions token permissions and must be confirmed on GitHub. `tools/termux_run.sh` starts/follows/downloads via the REST API; its JSON parsing was checked on sample JSON only.

## Stage-1 second training plan (2026-12-02)

The first pilot is owner-reported as 23 minutes 9 seconds of total workflow execution. The checkpoint report records 28,852 optimizer steps; the fetched shard contains 1,482 utterances and 5.331 hours of source audio. These are different quantities: source-audio duration is not workflow execution time.

The next Stage-1 run is prepared for four chained runs of 110 minutes each (440 minutes of requested Stage-1 wall-time budget), with a 500-minute estimated workflow guard. Each run requests at least 1,400 usable FLEURS utterances; because fetching reads complete parquet files, the actual count can be higher. After all source files have been read, the cursor begins a new epoch and records may be reused; the epoch and repeated source-ID counts must be read from the run log. Keep K=96 so the existing checkpoint can resume. The first run's exact elapsed time is owner-reported; each new run now writes `out/run_timing.json` with data-preparation, optimization/checkpointing, evaluation/sample, total Stage-1 process seconds, and workflow elapsed time before checkpoint saving.

FLEURS grouping no longer reads or stores gender metadata. Anonymous acoustic groups are created from spectral signatures only and are used solely for balanced sampling and held-out evaluation. They are not model inputs, gender labels, or claimed speaker identities. Each downloaded recording receives a unique key built from split, source index, row position and source ID; the source ID is retained separately, repeated source IDs are counted, and audio/transcript records remain paired. Each record stores its source-file/row locator, a SHA-256 digest of the normalized WAV, and an ephemeral shard-relative audio path. Audio is validated before training and again before cursor commit (UID uniqueness, non-empty transcript, mono 16 kHz WAV, duration, checksum, and source locator). The audio shard is temporary; later text stages must rehydrate the exact source recording and verify its checksum rather than treating the temporary path as persistent storage. Legacy checkpoint transcripts without provable audio pairing are moved to `manifest_legacy_unverified.jsonl`, stripped of gender/group metadata, and excluded from the verified manifest. Old centroids are retained only under anonymous legacy group keys, while gender-derived split labels are removed from active Stage-1 state. The UnitAE remains audio-only and receives no text, gender, or speaker-conditioning input.

Listening samples now use up to 10 seconds rather than the previous fixed 4-second window. Each sample also includes the cleaned input rendered directly through the same Griffin-Lim vocoder as a reference, separating vocoder limitations from acoustic-model reconstruction loss. The waveform renderer is still Griffin-Lim from reconstructed log-mel; this update does not claim to solve the mechanical/unclear presentation. Vocoder improvement is intentionally a separate evidence-led step after the longer Stage-1 run, using the new listening samples and held-out metrics.

The workflow's four-run chain is configured in the repository. Updated files include `voicelab/fleurs.py`, `voicelab/stage1.py`, `tests/test_fleurs.py`, `.github/workflows/train.yml`, `README.md`, and this handoff. Automatic dispatch of subsequent workflow runs still requires confirmation on GitHub; the local tests cannot verify GitHub Actions token permissions or remote execution.


## Dataset integrity gate (2026-12-02)

- `voicelab.fleurs migrate` quarantines the first pilot's transcript-only manifest because it has no stable audio UID, audio checksum, or source-row locator. Its records remain available in `manifest_legacy_unverified.jsonl`; they are not accepted as verified text/audio pairs. Old gender-derived `speakers.json` and `fleurs_*` state labels are excluded from active Stage-1 state.
- `voicelab.fleurs validate` runs after each shard fetch and before Stage-1 training. It verifies unique UIDs, non-empty transcripts, safe shard-relative paths, SHA-256, mono 16 kHz WAV format, duration, and source-row locator. `commit` repeats the validation before advancing the cursor.
- The shard audio path is explicitly marked ephemeral because GitHub runners do not retain `data/_stream` between runs. The manifest preserves the exact FLEURS source file/revision/row locator and the normalized audio checksum for later rehydration.
- The workflow no longer requests the FLEURS gender column.
- Local test coverage includes repeated source IDs with distinct audio/text, checksum tampering, legacy-manifest migration, and duplicate prevention across epochs.


## Sample-level voice reconstruction diagnostics (2026-12-02)

- Stage-1 listening samples now also produce `out/sample_metrics.json`.
- Each sample records normalized-log-mel acoustic reconstruction error, same-vocoder cleaned-input reference error, rendered model-output error, and the additional error introduced beyond the vocoder reference.
- `report.txt` includes group-level reference/model-output summaries.
- These values are diagnostic spectral distances, not perceptual MOS or proof of natural-sounding speech. Listening remains necessary.
- The model architecture, checkpoint format, optimizer state, unit count, and training objective are unchanged; existing Stage-1 checkpoints remain resumable.

## Vocoder reconstruction benchmark (2026-12-02)

- Added `experiments/vocoder_benchmark.py` as an isolated CPU benchmark for the current Griffin-Lim/FGLA path.
- It compares 64/128/256-bin mel inversion, 60-iteration Griffin-Lim, 100/300-iteration FGLA, and two oracle-phase references. Oracle-phase results are upper bounds only and cannot be used for normal inference because they require the reference waveform phase.
- The script writes listening WAVs and `benchmark.json`, ranking methods by log-spectral distance and spectral convergence against the exact input waveform.
- This experiment does not alter Stage-1 model weights, checkpoint format, optimizer state, training objective, or the production inference path. No candidate is promoted automatically; listening and held-out evaluation remain required.

### Initial benchmark observations

- On three available cleaned-input samples, the 256-bin mel analysis/synthesis round-trip produced lower log-spectral distance than the 64-bin and 128-bin candidates (approximately 2.75–2.81 dB in the tested 5-second excerpts). The 64-bin FGLA candidates were approximately 5.0–5.2 dB. This suggests that the current 64-bin spectral representation discards detail that a higher-resolution representation can preserve.
- This is an analysis/synthesis ceiling probe on recorded WAVs, not a trained-model comparison: the 256-bin path receives a fresh 256-bin analysis of the reference waveform. It cannot be substituted directly for the current model's 64-bin predicted mel output, and it does not establish improved generated-voice naturalness.
- More FGLA iterations (300 vs 100) did not materially improve the 64-bin round-trip in these excerpts. Therefore simply increasing iterations is not a justified next change.
- `tests/test_all.py` and `tests/test_clean.py` pass. `tests/test_stage1.py` exceeded the available 200-second execution window; no pass/fail result was obtained for that suite.

## Stage-1 resolution experiment preparation (2026-12-02)

- Added `--n-mels {64,128,256}` to Stage-1 audio-only training.
- 64-bin remains the default and retains the existing `unitae_s{stride}_k{K}.npz` checkpoint path for compatibility.
- 128/256-bin experiments use independent checkpoints (`..._m128.npz`, `..._m256.npz`) and feature-cache keys, so they cannot overwrite or silently resume the 64-bin baseline.
- `UnitAE` input/output dimensions follow the selected mel resolution. Sample synthesis and sample-level diagnostics use the same selected resolution.
- GitHub Actions exposes `n_mels` and passes it through chained rounds.
- Added `tests/test_resolution.py` for 64/128/256 feature shapes, model forward/loss, and cache separation.
- This is an isolated Stage-1 experiment only. It does not add speaker identity conditioning, phoneme labels, Bengali character training, transcript alignment, or sentence reading.
- Roadmap remains: Stage 1 = audio-only sound discovery/repetition across voices and speaking styles; Stage 2 = owner's voice recordings for Bengali vowel/consonant sound correspondence and recognition across unfamiliar speakers; Stage 3 = paired text/audio training for sentence and paragraph reading with reduced dependence on written transcripts.
- Verification: `tests/test_resolution.py`, `tests/test_all.py`, `tests/test_clean.py`, and `tests/test_fleurs.py` pass; Python compile check passes; 2-step end-to-end Stage-1 smoke runs created separate 64/128/256 checkpoints. These smoke runs verify execution only, not model quality.
- The long `tests/test_stage1.py` suite was not rerun in this change; the earlier handoff records that it exceeded the available execution window.


### Run-order clarification

For the current prototype, use `n_mels=64` first to continue the existing Stage-1 checkpoint. The 128/256 settings create new independent checkpoints; they are not drop-in upgrades of the 64-bin model. To compare resolutions scientifically, hold the audio corpus and evaluation samples constant. Do not move to Stage 2 or Stage 3 until Stage 1's audio-only speaking prototype has been evaluated and accepted.
