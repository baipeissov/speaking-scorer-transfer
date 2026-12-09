# Protocol: ICNALE Spoken Monologue as a zero-shot test set (FROZEN 2026-11-29)

Status: frozen 2026-11-29, before any model output or feature was produced for ICNALE (only label-free file metadata and spectra were
inspected, by Daniyal). Draft history in docs/superpowers/specs/2026-11-11-icnale-protocol-DRAFT.md. Changes go to the Deviation log. Terms noted from the ICNALE About page: no redistribution; Spoken Dialogue
interviewer speech must not be analysed (so Spoken Dialogue is OUT of scope); cite Ishikawa (2023, The ICNALE Guide, Routledge) and the SM module paper.

## Test set
- ICNALE Spoken Monologue (v2.1): about 4,400 samples, 1,100 speakers, Asian L1s; CEFR-type level per speaker from test scores / VST
  (A2, B1_1, B1_2, B2+), NOT from a rater. Test-only: never for training, selection or calibration.
- Design (reported by the teammate from the data): each speaker has 4 recordings = 2 topics x 2 attempts (about 60 s each).
- Unit of analysis: the SPEAKER (agreed 2026-11-26). The level is given per speaker, so every recording is scored, and the speaker score is
  the mean of that speaker's recording-level predictions. Level coded A2=1, B1_1=2, B1_2=3, B2+=4. Recordings are never treated as
  independent samples; all bootstraps resample speakers.
- Incomplete data (rule fixed before freezing): main analysis = mean over the speaker's available, usable recordings (at least 1);
  sensitivity = only speakers with all 4 usable recordings. "Unusable" = file missing, unreadable, or under 10 s of audio; decided from the
  file list and audio metadata only, before any model output. Counted from the file list (Daniyal, 2026-11-28, no model output): 4,400 mp3,
  1,100 speakers (950 learners + 150 ENS), every speaker has exactly 4 usable recordings (PTJ1, PTJ2, SMK1, SMK2), so speakers with
  fewer than 4 = 0 and the sensitivity analysis equals the main one (reported as such). Duration 36-70 s, median 60 s, total 73 h.
  13 exact duplicate CHN files ("(1)" copies) removed before the manifest.
- Corpus label conflict: TWN_080 and TWN_090 carry a different level in PTJ2 than in their other three files (audio and v2.1
  transcripts alike; probably swapped ids). Decision (made before any model output): both speakers are EXCLUDED from all analyses
  (948 learners). Majority vote or swapping would assume which recording belongs to whom, which cannot be verified without listening.
- Label source (checked by Daniyal 2026-11-28 in ICNALE_Survey_202603.xlsx, before any model output): there is no TOEIC Speaking
  column. "Proficiency Test + Score" gives an unspecified "TOEIC" (on the site's conversion formulas this is the L&R scale, max 990) for
  237/948 learners, any external test for 380/948; the other 568 (60%) presumably have a level from the VST vocabulary test only.
  Coverage depends on country (JPN: all have a test; PAK/PHL/SIN/THA: almost none).
  Decision: primary label = the CEFR-type level from the file names (only label available for all speakers).
  Secondary (descriptive): Spearman with the level within the 380 speakers with an external test vs the 568 without; Spearman with
  the TOEIC score among the 237 (TOEIC L&R measures listening/reading, not speaking - stated as such).
  Limitation: the source of the level differs by country, so country and label source are confounded.
- Recording channel (ICNALE site): SM was recorded by telephone on an answering machine (ICNALE Automatic Speech Collection System).
  Exception: PAK_090-100 (11 speakers) recorded in a computer room supervised by a local researcher (PAK_001-050 were also lab
  recordings originally but were replaced by telephone recordings in v1.1). Effective bandwidth is measured label-free on ALL files
  (energy share above 4 kHz from the spectrum; no listening), before any model output. Result (Daniyal, 2026-11-28): all 4,400 files
  44.1 kHz mono MP3 (LAME, 32-39 kbit/s); encoder lowpass 8.3 kHz (3,398), 5.5 kHz (1,000), 15.6 kHz (2). Effective band is
  telephone: outside PAK_090-100, median energy share above 4 kHz 2e-6 (-57 dB), <0.1% for 68% of files, 99.9% of energy below 2.7 kHz.
  PAK_090-100: median 0.0047 (-23 dB), 99.9% below 4.8 kHz (wider). Bandwidth differs by country (TWN, IDN, HKG, PAK narrower;
  JPN, ENS wider), so channel is confounded with country and with label source.
  Limitation (paper): ICNALE-SM is mostly narrowband telephone speech; WavLM, fluency (VAD) and GOP features were developed on
  wideband audio, so absolute feature values shift; channel differs by country. Expectation stated in advance: audio and GOP
  towers transfer worse here than on OpenEnded; the text tower is affected only through ASR errors. Pre-specified: main analysis on all
  948 learners; sensitivity without PAK_090-100; per-channel results descriptive. Audio, fluency and GOP features were all developed on wideband audio, so a channel effect is expected; reported
  as a limitation, per-channel results descriptive. Speech morphing: not mentioned for SM on the site; Ishikawa asked; answer: voice-altered (see Open items).
- Native speakers (ENS, 150) have no learner level: scored and reported descriptively only (mean prediction vs learner levels).
- Blinding: predictions are produced from a recording list WITHOUT the level column. Levels are joined to the predictions only at the
  evaluation step, after all predictions for the run are written.
- Audio transcribed with the same faster-whisper small settings as Chen (frozen in PROTOCOL_chen_frozen.md); audio features: same WavLM-base-plus
  statistics (60 s cap), same fluency features, same fusion stacks fitted on S&I dev. The monologue tasks are short, so the cap rarely binds.

## Models (all existing; no refitting)
- T: Qwen2.5-3B QLoRA (Kaggle, blind manifest, transcripts only). W: WavLM-large head `large60` (main; base-plus `final` secondary).
  F: fluency features. P: speechocean762 GOP heads (PROTOCOL_pronunciation_frozen.md). BERT baseline (descriptive).
- Stacks (StandardScaler + RidgeCV) fitted on S&I dev only: T+W+F+P (headline), T+W+F, W+F+P, T alone, W alone, P alone.
- Primary comparisons (paired speaker bootstrap): headline vs T alone; W+F+P vs T alone. No zero-shot LLM prompt.
## Metrics
Spearman vs ordinal level (primary, speaker-level bootstrap 2000, 95% CI); Kendall tau-b; mean prediction per level; paired-bootstrap claim rule
vs Qwen as in the audio protocol. No score mapping (ordinal levels only). Also Spearman within task type if the metadata give it.
Descriptive secondary analyses (no claims, no model choice depends on them):
- Attempt 1 vs attempt 2: paired difference of predictions within speaker. The second attempt follows the first on the same topic, so it may
  be genuinely better (rehearsal) as well as differ in what the model picks up; a difference is reported, not interpreted as a model flaw.
- Topic 1 vs topic 2: paired difference within speaker.
- One recording (attempt 1, topic 1) vs mean of 4: Spearman with level, to show how much the amount of speech matters.
## Expectations stated in advance
Range restriction (A2-B2+ only) and 4 coarse levels lower all Spearman values compared with Chen; text-only models are expected to rank by fluency
and length; the audio and fluency features are expected to be more useful here than on Chen because there is no examiner voice. Level labels come
from tests, so agreement with them is not agreement with human speaking raters.
## Channel check on S&I (run before ICNALE features; descriptive)
S&I eval audio (first 1,200 responses, as frozen) passed through a simulated telephone channel (`SIM_TELEPHONE=1`: 300-3400 Hz,
via 8 kHz; `scripts/audio_common.py`), W/F/P features re-extracted; models and S&I-dev stacks unchanged (fitted on clean audio);
transcripts unchanged (shipped ASR). Reported: Spearman on clean vs telephone eval for W, P, W+F+P, T+W+F+P (test-taker bootstrap).
Purpose: separate channel loss from format transfer on ICNALE. No ICNALE choice depends on it.

## Open items
- Speech morphing: RESOLVED 2026-12-09. Prof. Ishikawa (email to Alem): the distributed SM audio files were voice-altered, pitch and
  formant adjusted to mask the speaker; Spoken Dialogue audio was not changed. Recorded as a limitation (no change of analysis): W and
  P measure a modified voice; T only through ASR. Learned after all ICNALE results were logged.
- Audio must be obtained by Alemger directly from ICNALE (no redistribution between team members).

## Deviation log
- 2026-12-01: ICNALE ASR run with mlx-whisper `whisper-small-mlx` on the Apple GPU (greedy decoding, language en,
  condition_on_previous_text=False) instead of faster-whisper small beam 5 on CPU. Reason: time only (73 h of audio, CPU about
  3x real time = 20-27 h). Same Whisper-small weights; greedy instead of beam 5 is a known small accuracy cost. Decided before any
  ICNALE model output (only WavLM features existed; no transcript, prediction or label viewed).

## Results log

### 2026-11-29: S&I channel check (scripts/channel_check.py; n=1200, 300 test takers; diff = telephone - clean, test-taker bootstrap)
| Model | Clean | Telephone | Diff [95% CI] |
|---|---|---|---|
| W (large60) | 0.729 | 0.722 | -0.007 [-0.017, +0.004] |
| P | 0.545 | 0.489 | -0.056 [-0.088, -0.025] |
| W+F+P | 0.727 | 0.721 | -0.007 [-0.016, +0.003] |
| T+W+F+P | 0.754 | 0.752 | -0.002 [-0.005, +0.002] |
Reading: telephone band costs P (GOP) clearly; W and the stacks are essentially unaffected. ICNALE drops in W/stacks are therefore not explained by channel alone; P drops may be.

### 2026-12-03: ICNALE main results (scripts/icnale_eval.py, run once; 948 learners, speaker bootstrap 2000)
| Model | Spearman [95% CI] | Kendall tau-b | vs T |
|---|---|---|---|
| T (Qwen) | 0.379 [0.323, 0.428] | 0.289 | - |
| W (large60) | 0.379 [0.326, 0.429] | 0.290 | +0.001, comparable |
| P | 0.260 [0.201, 0.315] | 0.198 | -0.118, worse |
| W+F+P | 0.364 [0.309, 0.415] | 0.278 | -0.015, comparable |
| T+W+F | 0.376 [0.323, 0.426] | 0.288 | -0.002, comparable |
| T+W+F+P (headline) | 0.386 [0.331, 0.435] | 0.296 | +0.008, comparable |
Sensitivity without PAK_090-100 (n=937): unchanged (headline 0.385). Mean headline prediction by level A2 3.10, B1_1 3.24,
B1_2 3.73, B2+ 3.90 (monotone); ENS 4.97. One recording (PTJ1) vs mean of 4: 0.375 vs 0.386. Attempt 2 - 1: +0.02;
SMK - PTJ topic: -0.16. Per country (descriptive, headline): JPN 0.45, KOR 0.44, CHN 0.32, TWN 0.31, THA 0.22, SIN 0.20,
IDN 0.17, HKG 0.16, PAK 0.07, PHL 0.01. Label-source split (pre-specified secondary; survey CSV from Daniyal 2026-12-03, scripts/icnale_label_source.py): rho with the
level, external test (n=380) vs VST only (n=568): T 0.382 vs 0.453 (diff -0.07 [-0.18, 0.04]), W 0.410 vs 0.413, headline 0.405
vs 0.446 (-0.04 [-0.15, 0.07]); no detectable difference. Sensitivity with CHN_068/084/099 (score, no test name) counted as tested
(383/565): same. TOEIC (L&R, n=237): level vs TOEIC rho 0.96 (the level is essentially a TOEIC banding); headline vs TOEIC 0.41,
vs level 0.39. Reading: the weak ICNALE transfer is not explained by VST-based levels. Within countries with both groups the
direction is mixed (KOR 0.46 vs 0.20, TWN 0.39 vs 0.11, IDN -0.05 vs 0.45, CHN 0.30 vs 0.29; HKG tested undefined, one level).
