# Frozen protocol: zero-shot transfer from S&I to Chen (2022)

Frozen: 2026-10-28, BEFORE any Chen audio was transcribed by the main ASR or scored by the model.
Everything below is an analysis choice made without seeing a Chen result. Changes after this commit are deviations and
must be logged at the bottom with date and reason. The model, mapping and metrics are not to be tuned on Chen.

## 1. Test data
- Chen (2022) EdUHK English Speech Corpus, **learner recordings only** (48 sets in the corpus). The 30 official IELTS
  videos are excluded from the main result.
- The learner/video split of the 15 recordings in the current handoff is INFERRED (set id <= 48 = learner; 15 recordings
  with set id >= 50, bands 7.0-8.0, are presumed videos and kept in `data/chen_manifest_excluded.csv` for a possible
  labelled side analysis). The teammate's learner/video ID list and the 18 missing learner recordings will replace this
  inference. That is a data fact, not an analysis choice: the rule "learners only" is what is frozen.
- Chen is test-only: never used for training, calibration, model selection or choosing among the options below.
- Label: IELTS Speaking band (originally believed 5.0-6.5; actually 5.0-8.0, see deviation log). Provenance (the speakers' own test
  result vs a rater) is unconfirmed (Dr Chen asked, no reply). Treat as a limitation in the paper.

## 2. Unit of analysis
- Each Chen recording is ONE IELTS part (1, 2 or 3) of ONE set; in the handoff every `speaker_id` (= set id) occurs once.
- Primary unit: the recording, scored as a single response.
- If a speaker turns out to have several recordings, the speaker score = mean of that speaker's raw per-recording
  predictions, reported as a secondary analysis. With one recording per speaker this is a no-op.
- The S&I comparator is therefore PART-LEVEL (one response, no 4-part averaging), not the overall score.

## 3. ASR
- Main run: faster-whisper `small` (OpenAI Whisper small weights), beam 5, `condition_on_previous_text=False`,
  language en. This matches the S&I transcripts the model was trained on: the shipped baseline decode used OpenAI
  Whisper small, beam 5, `--suppress_blank`, `--dontconditionprevious` (`data/si_asr.jsonl`, README line 57).
  Note: CLAUDE.md said "Whisper large-v3"; that was wrong for S&I training.
- Robustness check only: mlx-whisper 0.4.3, `whisper-large-v3-turbo`, temperature 0 (the handoff's transcripts,
  `data/asr_chen_turbo.csv`). Also optionally manual transcripts if provided. Neither replaces the main run.
- Known mismatch: Chen recordings are 160-440 s long, S&I audio is decoded as short per-question files.

## 4. Model and prediction
- Qwen2.5-3B-Instruct + QLoRA adapter trained on the full S&I train set (11,858 part responses, 2 epochs,
  best-dev checkpoint, dev loss 0.1562). Adapter: Kaggle notebook `si-research` Version 2 output (`qwen3b/adapter`).
  Private; not released.
- Prediction: probability-weighted expectation over the half-point grid 2.0-5.5 (`predict.py`), transcript truncated at
  900 tokens (~650 words). Truncation is applied as-is; the number of affected recordings is reported.
- **Raw predictions only. No calibration for Chen** (the S&I calibrations are per S&I part P1/P3/P4/P5 and have no
  counterpart in IELTS parts 1-3). No calibrated variant is reported.

## 5. S&I -> IELTS mapping (frozen in `scripts/common.py`)
- Main (C): CES = 20*s + 85 (each S&I half-grade owns a 10-point Cambridge English Scale interval, mapped to its
  midpoint), then CES -> IELTS piecewise linear through the Cambridge anchors 5.0=154, 5.5=162, 6.0=169, 6.5=176,
  7.0=185, 7.5=191 (Cambridge Assessment English, "Comparing scores to IELTS: B2 First and C1 Advanced", 2019; anchors
  verified against the PDF 2026-10-28). Below 5.0 / above 7.5 the table has no rows: linear extrapolation with the
  end-segment slope.
- Sensitivity rows reported alongside: A = +80 (integer score = start of CEFR level), B = +90 (middle of level).
- Cambridge caveat to state in the paper: broad comparability only; the table is for overall B2 First / C1 Advanced
  scores, not speaking alone. CEFR lower bounds on the CES: B2 = 160 and C1 = 180 stated in that document.

## 6. Metrics
- PRIMARY: Spearman rank correlation between raw predictions and the IELTS band (no mapping needed).
- Secondary: Pearson, RMSE, bias, % within +-0.5 and +-1.0 band (mapped with C; A/B as sensitivity), bootstrap 95% CIs
  (2000 resamples), error by human band, scatter / ceiling plot (`scripts/evaluate.py`).
- In-domain comparator: S&I eval, part level, raw, n = 1200: Spearman 0.706 [0.674, 0.735], Pearson 0.720,
  RMSE 0.504, bias -0.015, within +-0.5 = 87.2% (S&I scale; `results/kaggle/si_eval_part_raw_metrics.json`).
  Overall-level S&I eval (calibrated, 4 parts averaged; Spearman 0.793) is NOT the comparator.
- Limitations stated up front: small n (45 recordings), single-part responses, unconfirmed label provenance.

## 7. Operationalisation (section required in the paper)
- S&I: per-part holistic CEFR-like grades (A2-C1+), one certified grader per part, scale 2.0-5.5 in 0.5 steps, criteria
  modelled on Linguaskill Speaking; overall = mean of four parts.
- Chen: IELTS Speaking band 5.0-8.0 for learners, one band per recording, provenance unconfirmed.

## Deviation log
- 2026-10-28 (before any Chen ASR with the main model or any scoring): DATA UPDATE, not an analysis change.
  The teammate's `chen_set_classification.csv` gives the learner/official-sample split. It replaces the inference in
  sec. 1 (set id <= 48 = learner), which was wrong: learners are 48 sets with ids 1-78 and bands 5.0-9.0; the 30 official
  samples (YouTube/Bilibili/chinaielts.org) were never downloaded. All 45 delivered recordings are learners (EdUHK MP3
  clips); 3 learners (75_p1, 76_p2, 78_p3, IELTS 9) are undelivered (VBLC player). Test set is therefore n = 45 learners,
  bands 5.0-8.0 (5.0 n=9, 5.5 n=12, 6.0 n=3, 6.5 n=6, 7.0 n=6, 7.5 n=3, 8.0 n=6), 3.3 h. The "5.0-6.5" statements in
  sec. 1 and 6 are superseded. Rule "learners only", model, ASR, raw predictions, mapping and metrics are unchanged.
  Bands 7.5-8.0 lie beyond the S&I ceiling (about IELTS 7.0 under mapping C): expect under-scoring at the top.
  Mapped metrics extrapolate further above 7.5; Spearman stays primary.
- 2026-10-28 (after the main run): the turbo robustness check (sec. 3) was NOT run. Reason: 17 of 45 turbo transcripts
  contain decoding loops (one 4-gram repeated >= 15 times) and 6 exceed 900 tokens, so it would not be a clean ASR
  comparison. Not a result-driven choice. Main result unchanged: raw predictions on faster-whisper small
  transcripts, Spearman 0.799 [0.618, 0.908], n = 45 (`results/kaggle/chen_metrics.json`).
- 2026-10-28 (after scoring, exploratory): Spearman by band subset on the raw Chen predictions, reported post hoc and
  descriptively as a check on the learner/sample split: bands 5.0-6.5 (n=30) 0.738; 7.0-8.0 (n=15) 0.776; all 0.799.
  Not used for any decision. Paper text corrected: the freeze preceded scoring (the turbo handoff transcripts and the
  30 -> 45 test-set update are disclosed).
- 2026-10-29 (after scoring; DEVIATION, reason = external clarification, not result-driven): MAPPING A REPORTED AS THE
  CORRECTED MAPPING. Dr Knill (S&I corpus lead), commenting on the draft (p. 3), clarified the S&I scale: a score of e.g. 4
  covers 4 <= x < 4.5, i.e. an integer marks the START of a level (our mapping A, CES = 20*s + 80). Mapping C (level/half-grade
  midpoint, CES = 20*s + 85) was pre-specified and frozen on 2026-10-28 when the papers did not say which convention applies.
  From now on the paper reports A as the corrected mapping and keeps C, as pre-specified, for transparency (B stays as the
  other sensitivity row). Nothing else changes: same predictions, same CES -> IELTS table, same metrics; Spearman (primary)
  is unaffected by the mapping. Raw predictions, n = 45. Mapped metrics, A (corrected): RMSE 0.78, bias +0.09, within +-0.5
  56%, within +-1 96% (`results/kaggle/chen_mapA_metrics.json`, `evaluate.py --mapping A`); C (pre-specified): RMSE 0.88,
  bias +0.42, 49%, 82%. A gives smaller errors, but the switch follows the clarification and was not chosen for that reason.
- 2026-10-29 (after scoring; exploratory, additions requested by Dr Knill's review): (i) per-part results and response-length
  correlations for S&I (P1/P3/P4/P5) and Chen (IELTS parts 1/2/3), `scripts/per_part.py`; (ii) the S&I baseline BERT graders
  (`sandi2025-challenge-sla-models`, raw outputs, no calibration) run on the same Chen small-ASR transcripts and on S&I eval as
  a contrast, `scripts/predict_bert.py`. Both are descriptive and post hoc; the primary Chen result is unchanged.

- 2026-11-12 (post hoc, Chen labels seen): `scripts/calib_samples.py` fits a linear score->band map on k random Chen recordings (k=3..20) and evaluates on the rest (500 repeats) to ask how many labelled samples fix the level. Analysis only; no model or protocol choice depends on it. Result: Qwen RMSE 0.78 (k=0, mapping A) vs 0.79 (k=20); fused model 0.68 -> 0.60. Own-model (SIMM) Chen runs are logged in PROTOCOL_own_frozen.md. Test-taker cluster bootstrap on S&I eval (`cluster_boot.py`) uses no Chen data.
- 2026-11-12 (planned, pending the user): examiner-stripped transcripts (`data/asr_chen_small_noexam.csv`) to be scored on Kaggle with the same adapter (`docs/kaggle/rescore_noexam_cell.py`) as a post-hoc sensitivity check; result to be logged here.
- 2026-11-26 (post hoc, Chen labels seen; suggested by Dr Banno's review of the draft, email 2026-11-24): (i) each S&I BERT part grader
  scored on Chen separately instead of only their average (same predictions as the 2026-10-29 entry, no new model run): Spearman P1 0.44
  [0.18, 0.65], P3 -0.34 [-0.61, -0.03], P4 0.03 [-0.26, 0.33], P5 0.59 [0.36, 0.75], average 0.46. (ii) Mapping D: S&I -> IELTS via the
  official IELTS-CEFR bands (ielts.org: B1 4.0-5.0, B2 5.5-6.5, C1 7.0-8.0), integer = start of level, IELTS = 1.5*s - 0.5, no CES.
  Qwen raw: RMSE 0.81, bias +0.32, within +-0.5 56%, within +-1 93% (A stays the main mapping; D is a sensitivity row). Both descriptive;
  primary Spearman unchanged. `scripts/mapping_d.py` -> `results/posthoc/mapD_bertparts_chen.json`.
- 2026-11-28 (post hoc, sensitivity): Qwen rescored on Chen transcripts with examiner sentences removed (crude filter: sentences with a
  question mark or examiner formula; `data/asr_chen_small_noexam.csv`), same adapter, prompt, truncation; private Kaggle notebook
  `oe-r3-chen-noexam` (cell `docs/kaggle/rescore_noexam_cell.py`; bitsandbytes reinstalled, Kaggle image no longer ships it).
  n=45: Spearman 0.828 [0.669, 0.915] (main run 0.799); mapping A: RMSE 0.672, bias -0.079, within +-0.5 68.9%, within +-1 95.6%.
  By band bias: 5.0 +0.32, 5.5 +0.50, 6.0 -0.07, 6.5 +0.13, 7.0 -0.72, 7.5 -0.69, 8.0 -1.10. Examiner speech did not inflate the ranking.
