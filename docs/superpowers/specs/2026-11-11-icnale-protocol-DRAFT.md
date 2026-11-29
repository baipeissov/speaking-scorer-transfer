# DRAFT protocol: ICNALE Spoken Monologue as a second zero-shot test set (NOT frozen; not to be committed until the data are in hand)

Status: drafted 2026-11-11 while access (registration, Terms of Use acceptance) is pending on Alemger. Becomes `PROTOCOL_icnale_frozen.md`
and is committed BEFORE any model output is produced for ICNALE. Terms noted from the ICNALE About page: no redistribution; Spoken Dialogue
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
  as a limitation, per-channel results descriptive. Speech morphing: not mentioned for SM on the site; Ishikawa asked [pending].
- Native speakers (ENS, 150) have no learner level: scored and reported descriptively only (mean prediction vs learner levels).
- Blinding: predictions are produced from a recording list WITHOUT the level column. Levels are joined to the predictions only at the
  evaluation step, after all predictions for the run are written.
- Audio transcribed with the same faster-whisper small settings as Chen (frozen in PROTOCOL_chen_frozen.md); audio features: same WavLM-base-plus
  statistics (60 s cap), same fluency features, same fusion stacks fitted on S&I dev. The monologue tasks are short, so the cap rarely binds.

## Models (all existing; no refitting)
Text: the Qwen2.5-3B QLoRA scorer (needs a GPU run on Kaggle; alternatively test without it); BERT baseline; audio head `final`; fluency stack;
fusion variants `all` (headline) and `all+so762`; zero-shot 3B LLM prompt adapted to CEFR levels is NOT included (would need a new prompt).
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
## Open items
File format and transcripts in the SM zip unknown; size unknown (disk: about 4 GB free, so download to an external drive or delete caches first).
