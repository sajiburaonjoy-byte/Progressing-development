# Voice-lab Stage-1 Mini Training & Unseen-Speaker Validation

## Scope and split

This was a deliberately small CPU experiment, not a full production training run.

- Training speaker A: `speaker2` — female voice, first 120 seconds of `speaker2_female_000.flac`.
- Training speaker B: `speaker3` — male voice, first 120 seconds of `speaker3_denoised_000.flac`.
- Unseen validation: `speaker4` — a different male voice, first 120 seconds of `speaker4_denoised_000.flac`.
- Only these three short clips were exposed to the run. `speaker4` was excluded from training and used only for unseen validation.
- The duplicate `speaker_validation` copy was not included.
- No transcripts, text targets, or owner reference voice were used.

## Run configuration

- Acoustic unit autoencoder: 300 update steps, 64 units, 16 ms frame stride, unit stride 4.
- Neural acoustic-unit sequence memory: 100 update steps, context length 8.
- Audio supplied: 120 seconds per speaker (4 minutes training audio, 2 minutes unseen audio).
- CPU execution with NumPy/SciPy; no GPU requirement.

## Acoustic reconstruction results

The metric is mean absolute error in normalized log-mel space; lower is better. The baseline predicts the average frame.

| Split | Model error | Average-frame baseline | Relative reduction |
|---|---:|---:|---:|
| Training | 0.394 | 0.807 | 51.2% |
| Held-out segments from seen training voices | 0.441 | 0.833 | 47.1% |
| Unseen male speaker (`speaker4`) | 0.465 | 0.738 | 37.0% |

- 60 of 64 acoustic units were used; effective unit count (perplexity) was 36.
- Unit-based speaker leakage estimate: 14.6%.
- These results show that the acoustic autoencoder learned a useful representation beyond the average-frame baseline, including on the unseen voice. They do not establish intelligible speech generation or speaker identity transfer.

## Neural sequence-memory results

- Training next-unit accuracy: 12.14%.
- Seen-speaker validation accuracy: 6.73% (1,680 pairs).
- Unseen-speaker validation accuracy: 3.46% (11,064 pairs).
- Training cross-entropy checkpoints declined overall, but validation accuracy is weak, especially for the unseen voice.

**Interpretation:** the current sequence memory has not learned robust long-range or speaker-generalizing speech-like sequences. The 100-step mini run is a smoke/diagnostic test, not enough evidence for a coherent autonomous voice generator.

## Gap correction included in this revision

The earlier prosody similarity calculation z-scored speaker medians across the speaker set and then used cosine similarity. With exactly two speakers, centering forces the two vectors to be opposites, producing a misleading -1 similarity regardless of the actual profile distance. It now uses an RBF similarity between speaker median features scaled by pooled within-speaker p90–p10 spread. A regression test covers the two-speaker case.

## Remaining gaps — not claimed as fixed

1. **Prosody is still descriptive only.** Pitch, voicing, energy, brightness and related statistics are stored, but they do not yet condition sequence prediction or waveform decoding.
2. **Cross-speaker phonetic alignment is unproven.** Shared acoustic units and prototype similarities do not establish that the same unit means the same phoneme across speakers. No phoneme labels or validated alignment objective exists in this audio-only stage.
3. **Waveform generation remains Griffin–Lim based.** It can introduce metallic, noisy or unstable artifacts. The generated sample must be judged by listening; numeric mel metrics cannot establish perceptual quality.
4. **Sequence generation remains short-context.** The current feed-forward predictor uses an 8-unit context and does not demonstrate coherent sentence-level speech.
5. **Non-vocal classification is not trained.** `.situation` material remains excluded from this voice-only run.
6. **Device validation is not done.** Runtime, memory, heat, battery and output quality have not been measured on Android, laptop or desktop hardware.

## Generated listening sample

`VoiceLab_stage1_neural_generated.wav` is the single autonomous sample exported from the trained neural unit memory. It is generated from a training-derived start context and learned unit transitions; it is **not** a reconstruction of the unseen speaker and is **not** a clone of that speaker. The unseen speaker is used only for the separate validation metrics above.

## Tests

- `python tests/test_voice_only.py` — PASS, including the new two-speaker prosody-similarity regression check.
- `python tests/test_units.py` — PASS.
- `python -m compileall -q voicelab tests` — PASS.
- This report does not claim that the entire test suite or a long-duration training run passed.
