# V6 merge: Griffin-Lim removed

## Result
- Griffin-Lim / Fast Griffin-Lim removed from the whole project (`tests/test_vocoder.py::test_griffin_lim_is_gone` checks this).
- Pitch is now an explicit continuous contour in semitones from the speaker's tonic (Sa). Voiced sound is a phase-locked harmonic sum, so no iterative phase search remains.
- V6 module merged as `voicelab/prosody_music.py` (Praat PSOLA if available, NumPy TD-PSOLA otherwise). Praat itself could not be installed or run in the build environment, so only the NumPy backend was executed here.

## Measured (real speech from the project data, 6 s windows)
- NumPy F0 tracker on a synthetic ground-truth signal: median error 1.7 cents, 0 octave errors, silence stays unvoiced.
- Vocoder given the original mel and original F0: F0 followed within 0.5 semitone in about 85-90 % of voiced frames, rms ratio about 1.1-1.3.
- Frame-to-frame F0 jump with a deliberately noisy ("model-like") mel: median 14 cents, 90th percentile 66-67 cents; original recording 16-18 / 80-90; Griffin-Lim on the same noisy mel had a higher amplitude flutter ratio (0.133-0.160 vs 0.086-0.116).
- Mini Stage-1 run (3 min of CPU training on 120 s per speaker, reference clip = 25 s of the held-out speaker): all 7 sample types rendered; generated-sample F0 frame-jump median 7-8 cents, p90 31-38 cents.
- Tests passed: test_all, test_vocoder, test_voice_only, test_units, test_clean, test_speech_music, test_handler (1 slow test skipped by default), test_separator, test_fleurs, test_native. test_stage1 was not run (it timed out in the earlier environment).

## Not established
- Naturalness and identity have not been listened to by a human. The mini run is a smoke test, not a quality result.
- Model-generated pitch: the text model still predicts mel only. Pitch comes from a reference contour, the V6 transfer, or tonic-relative unit prototypes.
- The 8 kHz-band shape correction is non-iterative but approximate; mel L1 is not claimed to beat Griffin-Lim, because pitch control was the goal.
- Rhythm, pause timing and intensity transfer are not done. The sequence/neural-memory gap is untouched (next-unit accuracy 6.7 % seen, 3.5 % unseen in the earlier mini validation).

## Revision 2 (after listening feedback)
Feedback: samples 4, 6, 7 sounded like a better Griffin-Lim with a male and a female voice together, less clear than the V6 test file.
Findings:
- The V6 test file is a real waveform of one speaker (PSOLA). Samples 4-6 were vocoded from a decoded mel that still carries the training speaker's formant movement, with the reference's average envelope added: a hybrid.
- A bug made voiced cycles shorter than 8 ms (female voices) count as unvoiced whenever a time map was used.
- PSOLA overlap-add tilts the broad spectrum: the 80-400 Hz region came out about 3-4 times too strong, which sounds boomy and male.
Changes: `voicelab/refvoice.py` (unit selection from the reference recording + time-mapped PSOLA + high-pass + envelope pull-back to the selected real frames). Samples 4-6 and `infer --reference-voice` use it.
Measured on 24 windows of an unseen male voice rendered through a 90 s female reference: long-term spectrum distance to the female reference 0.14 vs 0.41 to the male source (reference vs source: 0.47); the old envelope-mixing path could not be separated by this metric because it adds the reference envelope by construction. F0 within one semitone of the requested contour in 86 % of voiced frames.
Not established: how clear the words are (needs listening; content comes from a unit encoder with recon L1 about 0.35); needs 60-120 s of reference audio; Praat backend of prosody_music was not run here.
