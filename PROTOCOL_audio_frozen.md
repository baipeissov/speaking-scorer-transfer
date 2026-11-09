# Protocol: audio + fluency + text scoring, zero-shot transfer to Chen (FROZEN when committed)

Written 2026-11-09 from `docs/superpowers/specs/2026-11-09-audio-fusion-scorer-design.md`. This file is committed BEFORE any model
output is produced for Chen. Everything below was fixed using S&I dev only. Any later change goes in the Deviation log.
Related frozen protocol for the text model: `PROTOCOL_chen_frozen.md` (unchanged; mapping A is the corrected mapping there).

## 1. Test set and rules
- Chen: the same 45 learner recordings, `data/chen_manifest.csv`, test-only. Never used for training, selection or calibration.
- Raw predictions only; no calibration on Chen. ICNALE: not included (blocked on access/terms); if added later it is a new test set under this protocol.
- Primary metric: Spearman (raw prediction vs IELTS band), 2000-resample bootstrap 95% CI. Secondary: Pearson, RMSE, bias,
  within +-0.5/+-1 band (mapping A main, C and B shown). Also per IELTS part, and partial Spearman controlling words in the ASR transcript.
- Claim rule: model X is "better" than Y only if the paired bootstrap 95% CI of Spearman(X) - Spearman(Y) excludes 0; "worse" if
  it lies below 0; otherwise "comparable". Reference model Y = Qwen2.5-3B QLoRA text scorer (Chen Spearman 0.799).

## 2. Models (all trained on S&I train / dev only; local; no release)
- Audio features: WavLM-base-plus (`microsoft/wavlm-base-plus`), frozen. Per response: mean and std over all frames of every layer
  (13 layers x 768), computed in 30 s windows, input normalised per window (zero mean, unit variance), at most **60 s of audio per
  response** (S&I responses with several files: files in `file_id` order until the 60 s budget is used). Chen: the first 60 s of the
  recording (same rule). Trailing remainders < 0.25 s dropped.
  Deviation from the design document: WavLM-large was benchmarked first (about 10x real time on this Mac, about 22 h for the S&I
  train set) and replaced by base-plus (about 37x real time) because of the compute budget. Not result-driven.
- Audio head (`scripts/train_audio_head.py`): learned softmax weights over layers, LayerNorm, MLP; MSE on the S&I part score;
  AdamW; early stopping on dev Spearman; 3 seeds averaged. Hyper-parameters (chosen on S&I dev from a 12-config grid, hidden {128,256,512} x lr {1e-3,3e-4} x dropout {0.2,0.4}, dev Spearman 0.706-0.719, i.e. flat; log in logs/audio_grid.txt): hidden 256, lr 3e-4, dropout 0.2, weight decay 1e-2, patience 8. Training set: first 3000
  responses of the seeded, part-stratified order of S&I train (the order is fixed by `scripts/extract_wavlm.py`, seed 0).
- Fluency features (`scripts/fluency_features.py`): Silero VAD on the full audio; pause = gap >= 0.25 s inside a file, long pause
  >= 1.0 s; features: speech_ratio, pauses_per_s, mean_pause, long_pause_ratio, speech_rate, articulation_rate, filler_rate,
  repeat_ratio (words from the Whisper-small ASR; note that Whisper tends to omit fillers/repetitions, so these two are weak).
  Chen: faster-whisper small transcripts (`data/asr_chen_small.csv`), full recording.
- Text model: the existing Qwen2.5-3B QLoRA scorer, raw `pred_si` (`results/kaggle/pred_chen.csv`), unchanged.
- Fusion (`scripts/fusion.py`): standardise + RidgeCV (alphas 1e-2..1e3, 5-fold) fitted on the S&I dev responses that have all
  inputs; applied unchanged to S&I eval and Chen. Variants: text, audio, fluency, text+audio, text+fluency, audio+fluency, all.
  Pre-declared headline variant: **all** (text+audio+fluency).
- Prompted-LLM baseline (`scripts/predict_llm_zeroshot.py`): base Qwen2.5-3B-Instruct-4bit (MLX, local), zero-shot, IELTS-band
  prompt exactly as in that script, expectation over band tokens 4.0-9.0; Spearman only. A weak stand-in for GPT-class graders.

## 3. Comparisons reported (all on common ids)
S&I eval (in-domain, n up to 1200, part level) and Chen (n=45): Qwen text, BERT S&I baseline (results/bert), prompted LLM (Chen),
audio, fluency, every fusion variant. Per-part tables for S&I and Chen.

## 4. Known limitations stated in advance
n=45 on Chen (wide CIs; expect "comparable" verdicts); Chen recordings are long-form and differently recorded; audio is capped at
60 s per response; Whisper-small ASR drops fillers; no pronunciation labels in S&I, so no pronunciation claim; base-plus not large.
IELTS parts 1 and 3 are dialogic: the Chen audio (and its ASR text) may contain interlocutor speech that neither the VAD nor the
ASR separates from the candidate; this was not checked (the agent does not listen to audio), so audio and fluency features on Chen
may include examiner speech and pauses between turns.

## Deviation log
- 2026-11-09 (post-freeze, not result-driven): (1) zero-shot LLM baseline (3B local) run on Chen after the freeze: Spearman about 0, reported as a weak baseline only.
  (2) The audio head was retrained after Chen scoring, when S&I dev had grown from 876 to 883 extracted responses (the extraction chain kept running);
  Chen predictions use the head trained with 876 dev responses (S&I eval numbers use the 883 version; difference in dev Spearman 0.718 vs 0.719).
  (3) Extraction chain stopped after eval (train stays at 3000, as frozen). (4) Fusion for S&I eval reads the 1200 eval responses.
- 2026-11-09 (post hoc, descriptive, added after Chen results were seen): unfitted De Jong-style composite (`scripts/dejong_composite.py`, after
  Uehara 2026 arXiv 2608.26137: pause ratio -, mean length of run +, speech rate +, long-pause rate -; z-scored on S&I dev, no fitting).
  Result: Chen Spearman 0.592 [0.349, 0.763] (in-sample z: 0.643), worse than Qwen (CI of the difference excludes 0 for the dev-z version);
  S&I eval 0.486. It does NOT replace the pre-declared headline (variant `all`). The fitted fluency stack (0.743) is better than the unfitted composite here.
