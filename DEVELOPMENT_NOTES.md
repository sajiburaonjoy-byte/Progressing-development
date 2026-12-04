# Voice-lab revision notes — style/tone stage

## Changes in this revision

- The text-to-mel model no longer accepts speaker-ID embeddings. A non-zero `n_spk`
  configuration is rejected, and the trainer defaults to style-conditioned training.
- Style references are centred independently across mel frequency bins before encoding.
  This removes the reference recording's stationary spectral envelope; the reference
  contributes dynamic pitch/energy movement, articulation and speaking-rate cues.
- The inference CLI now requires `--style-ref` for style-conditioned checkpoints.
- The audio-only stage removes each recording's stable spectral envelope before unit
  learning, uses one codebook level by default, applies light temporal latent smoothing,
  and uses more Griffin-Lim iterations for listening samples.
- The stage-1 speaker-leak report now reads the base codebook indices correctly when
  residual codebook levels are explicitly enabled.
- Speaker-ID adaptation code and its experiment were removed because they conflict
  with the requested style-only objective.

## Verification

Passed:
- `python tests/test_all.py`
- `python tests/test_clean.py`
- `python tests/test_fleurs.py`
- Python compile check
- Small stage-1 training/evaluation smoke test
- Stage-1 evaluation smoke test with four codebook levels
- Style-only train/infer smoke test

The full video-ingest `tests/test_stage1.py` integration test did not finish within the
available execution window. The smaller stage-1 smoke tests passed.

## Speaker-2 sound-effect limitation

The archive contains two mono files under `data/audio/speaker2/`:
`speaker2_female_000.flac` and `speaker2_female_001.flac`. They do not contain a
separate stereo side channel or an isolated effect stem. The originals have therefore
not been destructively edited. A sound effect mixed into the same mono channel as speech
cannot be safely removed with a stereo mid/side mask, and an unreviewed aggressive
filter could damage the speaker's consonants and voice. The exact affected file and
approximate time region must be identified before making and validating a cleaned copy.

## Follow-up: female speaker effects, identity leakage and synthetic stability

- `speaker2_female_000.flac` and `speaker2_female_001.flac` were repaired by lossless FLAC re-encoding. Their actual decoded durations are 600.048 s and 154.27475 s (754.32275 s combined). The prior 001 STREAMINFO frame count was inconsistent with its decodable audio; both repaired files pass `flac -t`.
- `tools/clean_speaker2_effects.py` aligns the known video3 mid snippets to the correct segment and uses their paired side snippets as a conservative, time/frequency-smoothed mask. It changed 12 confidently aligned events in segment 000 and 2 in segment 001. Ten catalogue entries were left untouched because their audio alignment was below the confidence threshold; this avoids cutting speech by guessing. Original files are preserved under ignored `work/speaker2_originals/` in the working tree, not in the release archive.
- The text/acoustic corpus now removes each utterance's stationary per-frequency spectral envelope before training. This applies to both training targets and global mel statistics (normalization version 2), so the decoder is not trained to reproduce the reference speaker's stable timbre. Style references continue to provide relative dynamics and rate only.
- Stage 1 now applies a batch-level speaker-mean invariance penalty (weight 0.2) to the continuous latent representation. The synthetic integration test includes a speaker-leak guard; the report still measures and exposes residual leakage rather than claiming it is zero.
- Griffin-Lim/FGLA now starts from coherent bin-phase progression rather than independent random phase per frame. Generated log-mel is lightly smoothed over time (sigma 0.55 frames) before vocoding to reduce frame flicker without heavy blurring.

### Verification

- `python tests/test_all.py` — PASS
- `python tests/test_clean.py` — PASS
- `python tests/test_fleurs.py` — PASS
- `python tests/test_handler.py` — PASS (1 expected skip)
- `python tests/test_units.py` — PASS
- `python tests/test_stage1.py` — PASS, including speaker-leak guard and repeated training/resume
- Python compile check — PASS
- Both female-speaker FLAC files — `flac -t` PASS

### Remaining audio-review limitation

The cleanup is deliberately conservative: 14 of 24 effect snippets were confidently aligned and masked; 10 were not altered. The user should review the cleaned female-speaker samples by listening, because the project environment cannot establish perceptual preservation of every consonant or confirm that every residual effect is inaudible. No first-speaker audio was changed.

## Four new videos (speaker3, speaker4, music_speech)

- video1 (BrahMos, 2352.9 s, mono in effect) -> `data/audio/speaker3/` (4 x ~600 s). Already very clean (SNR 47-51 dB); mild denoise strength 0.4: SNR +5..+8 dB, speech level change -0.02 dB. See `reports/speaker3_denoised_denoise_report.json`.
- video3 (AI time, 341.8 s) -> `data/audio/speaker4/`. Noisy (SNR 21.2 dB, low-frequency noise and a 62 Hz hum): strength 0.6 -> SNR 29.3 dB, speech level change -0.7 dB (mostly the 60 Hz high-pass). Speech-frame energy per band changes -1.2..-1.8 dB (500-2500 Hz -1.2, above 2500 Hz -1.8..-2.0), i.e. consonant bands are lowered about as much as the rest. Listen before trusting; stronger (0.8) is -0.2..-0.4 dB worse for the same bands.
- video2 (1086 s, mono) and video4 (456.6 s, stereo: side/mid median -19.7 dB, 54 % of the frames above -20 dB) contain background music -> first stored in `data/music_speech/`, then (owner decision: learn the situation, no extra filtering) moved to `data/audio/speaker5` (video2) and `data/audio/speaker6` (video4) with `.asis` markers (no stage-1 denoise). Owner: video 2 and 4 are two different speakers; the four video speakers (speaker3 = v1, speaker4 = v3, speaker5 = v2, speaker6 = v4) are all male and all different.
- Speech-over-music: `voicelab/speech_music.py`, `UnitAE.loss(target=...)`, stage1 flags `--music-prob/--music-dir/--music-snr`. Verified: `tests/test_speech_music.py`; a 300-step real-data smoke run (4 speakers x 70 s) ran end to end: error with music 0.518 (clean input 0.461) on seen voices, 0.613 (0.513) on an unseen voice. That is a smoke test, not a quality result.
- NOT done: separating the real music from the real speech in video2/video4 (needs a trained separator; the handler's extractor is still a stereo-mask baseline), and no listening test (I cannot hear).

### Trial run on all six speakers (this sandbox, 4.2 min, 10,294 steps, K=96, 16 ms units; not a real training)
Held-out speakers chosen by the frozen hash rule: speaker4 and speaker5 (so speaker5, a music recording, is an UNSEEN voice/situation here). Error train 0.319, seen-voice held-out 0.307, unseen voices 0.333 (average-frame baseline 0.837 / 0.843 / 0.680). Per speaker: speaker1 0.347, speaker2 0.342, speaker3 0.305, speaker4 0.351, speaker5 (music) 0.326, speaker6 (music) 0.234. Speaker leak 28.7 %: with only four training speakers, each recorded in a different situation, "which situation" and "which speaker" cannot be told apart by this number; expect it to fall with more speakers. Per-speaker error lines were added to `out/report.txt`.

## Situation learning, effects, separator (this revision)
- `voicelab/speech_music.py: situation()`, stage1 `--situation-prob/--effect-dir`: speech + music + real effect clips (-15..+6 dB re speech, ~1 per 12 s) learned as is. Smoke run (4 speakers x 70 s, 250 steps): runs end to end; errors are not meaningful at that length.
- `voicelab/handler/separator.py`: mask separator (mel-grid ratio mask on the mixture STFT, 4 dilated residual blocks, 96 channels; input = log mid mel, log side/mid ratio, has-side flag). Trained on the handler's synthetic mixtures with known stems; speech stems exclude folders marked `.situation`. Tests: `tests/test_separator.py` (identity speech + rest = mix, loss falls, resume).
- Measured in this sandbox only: 586 steps (3.8 min, batch 8), 16 validation mixtures, 11 with speech: SI-SDR improvement speech+music +2.0 dB (4 mixtures), effect before speech +5.8 dB (1 mixture), speech+noise -5.5 dB (3 mixtures, already 23 dB clean), clean speech 44 dB after (cap 50). This is a start, NOT the handoff target (+8 dB at 0 dB SNR); it needs the long GitHub run. SI-SDR is capped at 50 dB so an already-clean mixture cannot dominate the average.
- The held-out split of stage 1 is frozen by path hash on first use; with 6 speakers it picked speaker4 and speaker5.
- All six speakers trained (`--train-speakers`): 19,180 training windows (15,120 before), no held-out speakers. 1.5-minute check run on real data with situation mixing: train error 0.362, seen-voice held-out 0.346; per speaker 0.392 / 0.395 / 0.364 / 0.351 / 0.288 (speaker5, music) / 0.254 (speaker6, music); speaker leak 26.2 %. A short run, not a quality result.
