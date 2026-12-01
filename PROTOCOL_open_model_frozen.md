# Protocol: open-data scorer ("open model") (FROZEN 2026-12-01)

Status: frozen 2026-12-01, before any open-model head or stack was trained and before any open-model output exists for any test set.
Done before the freeze (inputs only, no labels used): speechocean762 WavLM-large statistics and faster-whisper small transcripts
(2026-11-30), fluency features and GOP features started 2026-12-01. Draft: Daniyal; decisions: Alem (2026-12-01). Extends the audio,
pronunciation, WavLM-large, L2-ARCTIC and ICNALE protocols and changes none of them. Changes after this commit go to the Deviation log.

## 1. Question
Can a scorer trained only on openly licensed data, with no S&I data anywhere in training, selection, calibration or stacking, rank
spontaneous L2 English speech from other tests? Unlike the S&I-trained models, it could be released (sec. 8).

## 2. Training data
- speechocean762 (OpenSLR 101, CC BY 4.0) official TRAIN split only: 2500 read utterances, 125 speakers. Labels used: total
  (primary), accuracy, fluency, prosodic (sensitivity score only). Official TEST split (2500, 125 speakers): in-domain sanity check O0 only.
- Speaker-disjoint partition of TRAIN (sklearn GroupShuffleSplit, random_state 0, speaker = first 5 digits of the utterance id):
  B = 20% of speakers (stack hold-out); A = the rest. Inside A, a further split (test_size 0.125, random_state 0) gives A_es, used
  only for early stopping of the W head; A_fit = A minus A_es.
- Not used: L2-ARCTIC (no proficiency labels; may get its own protocol), OpenEnded Gemini-labelled train/dev, S&I, Chen, ICNALE,
  OpenEnded human test.

## 3. Inputs (identical extractors at training and test time)
- Transcripts: faster-whisper `small`, beam 5, condition_on_previous_text=False, language en (`scripts/asr_chen_small.py`; requires
  av<16 with faster-whisper 1.2.1). For each test set, the transcripts already fixed by that set's protocol are used.
- W: microsoft/wavlm-large per-layer mean/std statistics, 30 s windows, 60 s cap (`scripts/extract_wavlm.py: extract_response`),
  shape [2, 25, 1024].
- F: the 8 intensive fluency features of `scripts/fusion.py: FLUENCY_COLS` (`scripts/fluency_features.py`, Silero VAD + transcript).
- P: alignment-free GOP statistics (`src/pron/extract.py`, facebook/wav2vec2-lv-60-espeak-cv-ft), all features except n_phones and
  n_frames. Canonical phones come from the ASR transcript in training as at test time, so train and test inputs are built the same way.
  (The prompt-text GOP is computed on speechocean762 for one descriptive in-domain comparison only; it is not part of the model.)
- Missing values (e.g. empty transcript): replaced by the A medians stored with the model.
- No text model: in read speech the transcript is the prompt.

## 4. Model (no tuning beyond what is written here)
- W tower: `train_audio_head.py` head (softmax layer weights -> LayerNorm -> MLP), defaults hidden 256, lr 1e-3, wd 1e-2, dropout 0.2,
  up to 60 epochs, patience 8, trained on A_fit with early stopping on A_es Spearman; seeds 0, 1, 2 averaged.
- F tower: StandardScaler + RidgeCV(alphas = logspace(-3, 3, 13)) on A.
- P tower: StandardScaler + RidgeCV(alphas = logspace(-3, 3, 13)) on A.
- Stack: StandardScaler + RidgeCV(alphas = logspace(-2, 3, 20), cv 5) on B, inputs = tower outputs. Towers are not refitted after the
  stack is fitted. Primary model = stack of W+F+P. Variants with their own stacks on B, for ablations: W, F, P, W+F.
- Primary score: `total` model. Sensitivity score OM-z: the same pipeline trained separately for accuracy, fluency and prosodic; each
  output z-scored with the mean and SD of its predictions on B; OM-z = mean of the three z-scores.
- Nothing is selected on, fitted to or calibrated on any spontaneous-speech or test data. No mapping to any test's scale.

## 5. Runs
| Run | Data | Target | Unit / bootstrap | Who |
|---|---|---|---|---|
| O0 | speechocean762 test (in domain, sanity) | total (also accuracy, fluency, prosodic) | utterance; speaker bootstrap | Daniyal |
| O1 | S&I eval (n=1200) | part score | test-taker cluster bootstrap | Alem |
| O2 | Chen (n=45, reused, secondary) | IELTS band | recording bootstrap | Alem |
| O3 | ICNALE-SM (948 learners) | level code 1-4 | speaker mean; speaker bootstrap; all ICNALE frozen rules (incl. PAK_090-100 sensitivity, Kendall tau-b) | Alem |
| O4 | OpenEnded human test (n=1000) | holistic as in its frozen protocol | speaker bootstrap | Alem |
- Each run is scored once with the package frozen after O0 (sec. 7). Daniyal does not run the package on, and does not receive
  features or per-item outputs for, O1-O4; Alem sends back only summary numbers.
- O0 stop rule: if the O0 Spearman for total is below 0.60, the package is not handed over; the cause is reported and any fix is
  logged as a deviation before a new O0.

## 6. Metrics and claim rule
- Primary: Spearman with 2000-resample bootstrap 95% CI (unit as in sec. 5); Pearson reported beside it on O0.
- Comparison on O1-O4: primary open model vs the S&I-trained `T+W+F` on the same ids, paired bootstrap of the Spearman difference;
  "better" / "worse" only if the CI excludes 0, otherwise "comparable".
- Descriptive: ablations W, F, P, W+F; OM-z; prompt-based vs ASR-based P tower on O0.

## 7. Package handed to Alem (after O0)
`predict_open.py` (manifest id,audio_path + transcript CSV -> W, F, P inputs -> tower outputs and all stack variants, optionally
reusing existing WavLM-large .npz files), model file (W head weights for 3 seeds x 4 targets, ridge towers, stacks, A medians,
B z-score constants, feature names), `requirements.txt` with versions (av<16), and the O0 numbers. Its SHA-256 is written in the
Results log before Alem runs O1-O4.

## 8. Expectation stated in advance
- O0 total: Spearman about 0.7-0.8.
- O1-O4: Spearman 0.3-0.55; "worse" than `T+W+F` on every spontaneous set; O3 lowest (person-level CEFR, telephone channel).
  A null result is reportable.

## 9. Licences and data handling
- speechocean762 CC BY 4.0: a released model credits Zhang et al. (2021). microsoft/wavlm-large (MIT), wav2vec2-lv-60-espeak-cv-ft
  (Apache-2.0), faster-whisper small (MIT), Silero VAD (MIT).
- Test-set rules of the S&I, Chen, ICNALE and OpenEnded protocols apply unchanged. Features, transcripts and per-utterance outputs stay
  outside git; ICNALE material is never sent to anyone.

## Deviation log
(none yet)

## Results log
- 2026-12-02, O0 (`scripts/open_model/train_open.py` -> ~/open-model/results/o0.json; run after the freeze commit b2fd374).
  Split: A_fit 1740 utt / 87 spk, A_es 260 / 13, B 500 / 25, test 2500 / 125. W head A_es Spearman (total) 0.835-0.838.
  Stack coefficients for total (standardised W, F, P): 0.559, 0.114, 0.291.
  O0 total, primary W+F+P: Spearman 0.727 (speaker bootstrap 95% CI 0.672-0.769), Pearson 0.711. Above the 0.60 stop rule; slightly
  below the expected 0.7-0.8 range's middle. Variants (Spearman): W 0.733, F 0.439, P 0.616, W+F 0.729.
  Primary per target: accuracy 0.685, fluency 0.798, prosodic 0.791. OM-z vs total 0.736 (0.682-0.778).
  Descriptive: P tower with prompt-text canonical phones 0.681 vs ASR-transcript 0.616.
  2 of 5000 so762 transcripts empty -> GOP NaN -> median-imputed (as frozen).
- Package `open_model_v1.tar.gz` SHA-256 0747dd790cc4c26ed2204bb04c08ccbd448348e2b838921d20cf4480d49d5bbd
  (model file open_model_v1.pkl 8b8f28c3a77fc9b0c5866eda8a19c896df3bc89c47478d0376ca6f4a2e4f6e18). predict_open.py rerun from audio on
  so762 test reproduces the training-time predictions (max diff 0; with fresh WavLM extraction 1e-6). Handed to Alem for O1-O4.
