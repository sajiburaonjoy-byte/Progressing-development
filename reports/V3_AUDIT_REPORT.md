# Voice-lab V3 source audit report

## Scope

This audit covers the pre-text, voice-only Stage-1 source in this archive. It checks module contracts, data flow, train/validation separation, sampling, checkpoint continuation, and the newly added acoustic/prosody memory artifacts. It does not claim perceptual speech quality or smartphone performance.

## Corrected execution flow

1. `stage1.list_files()` discovers audio and excludes any speaker folder marked `.situation`.
2. `stage1.Data` applies the explicit train/held-out split, loads the selected audio, builds normalized log-mel frames, and divides windows into training, seen-speaker validation, and unseen-speaker validation.
3. Training windows are sampled with equal total probability per training speaker, then evenly within that speaker. More files from one speaker no longer increase that speaker's total sampling mass.
4. `UnitAE` learns the shared quantized acoustic representation. The speaker-mean invariance penalty is applied only when a batch contains at least two speakers.
5. `unit_analysis.analyze_units()` reads training windows only and exports unit prototypes, unit similarity, speaker unit distributions, transition counts, and row-normalized transition probabilities.
6. `prosody_memory.build_prosody_memory()` reads training speakers only and exports F0, voicing confidence, RMS, spectral centroid, flatness, pitch movement, and per-unit descriptive prototypes.
7. `UnitSequenceMemory.initialize_from_similarity()` seeds its token embeddings from the acoustic-unit similarity matrix. `fit()` then learns next-unit prediction from training-speaker sequences only.
8. The sequence memory is evaluated separately on seen-speaker held-out windows and the fully unseen speaker. These sequences are never passed to `fit()`.
9. Autonomous generation starts from an observed training-sequence prefix, not a uniformly random token prefix. The generated IDs are decoded by the UnitAE and rendered with the current Griffin-Lim path.
10. When supplied, `reference.wav` contributes a stable spectral profile and a phase initialisation for experimental renders. It is not used as a training speaker and this is not verified voice identity transfer.

## Defects and gaps fixed in this audit

- GitHub workflow shell fallback incorrectly still requested `speaker4`, although that folder is empty. It now defaults to the three populated speakers: `speaker1 speaker2 speaker3`; `speaker_validation` remains held out.
- Added workflow preflight checks for every requested speaker folder.
- Stage 1 now fails early if any requested training speaker has no eligible training windows or any requested held-out speaker has no unseen-validation windows.
- Training sampling was balanced by speaker rather than by file.
- Validation block hashing now uses relative recording paths, making the split stable across different checkout/Termux absolute paths.
- Checkpoint continuation now checks a SHA-256 manifest of the selected audio files and the split algorithm version. Changed audio or a pre-manifest checkpoint cannot silently resume.
- Neural unit generation now begins with a real training-derived context.
- Acoustic transition outputs now contain both counts and row-normalized probabilities.
- Prosody speaker similarity now centers and scales feature dimensions before cosine comparison.
- Acoustic-unit similarity now initializes neural token embeddings through positive-eigenvector factorization.
- Listening sample selection now prioritizes unseen-speaker examples even when a reference recording is supplied.
- Reference-render output names now say `experiment`, avoiding a false claim of completed voice cloning.

## Current connection map

| Component | Reads | Produces | Downstream connection |
|---|---|---|---|
| `Data` | selected speaker audio | normalized mel windows and strict splits | UnitAE, analysis, memory |
| `UnitAE` | training mel windows | acoustic unit IDs and reconstruction | unit analysis, sequence collection, decoder |
| `unit_analysis` | training-only unit IDs and mel | prototypes, similarity and transition matrices | similarity initializes neural memory; transition matrices remain diagnostic artifacts |
| `prosody_memory` | training-only waveform frames and unit IDs | descriptive speaker/unit prosody profiles | saved for later use; not yet connected to the neural predictor or waveform decoder |
| `UnitSequenceMemory` | training-only unit sequences and similarity-based initial embeddings | next-unit predictor and autonomous token sequences | UnitAE decoder |
| Reference profile | owner-provided reference WAV | stable spectral profile and phase initialisation | experimental Griffin-Lim rendering only |

## Remaining coverage gaps — not falsely marked fixed

1. **Cross-speaker phonetic alignment:** shared code IDs and similarity matrices do not prove that the same code means the same phoneme across speakers. There are no phoneme labels or a contrastive alignment objective yet.
2. **Prosody-conditioned generation:** prosody statistics are extracted and stored, but they are not yet consumed by the sequence predictor or conditioned into the decoder. The model does not yet generate controllable pitch, tone, expression, and rhythm from that memory.
3. **Vocal/non-vocal recognition:** `.situation` folders are excluded; this stage does not train a general vocal-versus-non-vocal classifier. That needs a separately labelled non-vocal corpus and is not part of this voice-only run.
4. **Speech-quality vocoder:** Griffin-Lim remains the waveform renderer. It can still produce metallic, noisy, or shrill output. A higher-quality CPU-capable vocoder is still required.
5. **Reference identity transfer:** spectral-envelope addition and phase initialisation do not guarantee that the generated waveform sounds like the reference person. This must not be described as voice cloning until a dedicated identity-conditioned model and listening/measurement validation exist.
6. **Long-range sequence learning:** the current neural memory is a compact feed-forward next-unit predictor with a short fixed context, not a recurrent or transformer sequence model. It is an early local-pattern memory, not coherent speech generation.
7. **Device validation:** CPU-only code paths exist, but memory use, runtime, battery/thermal behaviour, and output quality have not been measured on an Android phone, laptop, or desktop.

## Verification

Passed individually:

- Python compile check for `voicelab` and `tests`.
- `tests/test_all.py`
- `tests/test_clean.py`
- `tests/test_fleurs.py`
- `tests/test_handler.py` (one expected skip)
- `tests/test_units.py`
- `tests/test_voice_only.py`
- `tests/test_speech_music.py`
- GitHub Actions workflow YAML parse.
- ZIP integrity check.

`tests/test_stage1.py` exceeded the available execution window and is not marked as passed. The tests use synthetic/smoke inputs; they do not establish real-world audio quality.

## Training split currently configured

- Training: `speaker1`, `speaker2`, `speaker3`.
- Unseen validation: `speaker_validation`.
- Future fourth training voice: empty `speaker4` slot; add it only after the new single-speaker audio is supplied.
- `speaker5` and `speaker6`: excluded because their folders carry `.situation` markers.
- Owner reference: `data/reference_voice/reference.wav`, separate from training and not present in this archive.
