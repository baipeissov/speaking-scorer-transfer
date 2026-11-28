# Protocol: pronunciation tower (FROZEN 2026-11-26)

Status: frozen 2026-11-26, before any GOP feature was extracted from S&I, Chen or OpenEnded and before any OpenEnded score was seen.
Only the speechocean762 head validation (sec. 4) was run beforehand. Changes after this commit go to the Deviation log. It extends the
audio, multicorpus and own-model protocols and changes none of them.

## 1. Hypotheses
- H1: adding pronunciation features improves S&I eval over text+WavLM+fluency (reference: fusion variant `all`, part-level Spearman 0.741).
- H2: the gain carries over to Chen (reference: `all`, Spearman 0.820, n=45).
- H3: pronunciation features transfer to a second, larger out-of-domain set: OpenEnded human-rated test split (n=1000, sec. 2b).
- A null result on any is a valid, reportable outcome.
- Expectation stated in advance: H1 small gain or null; H2 "comparable". The speechocean762 WavLM heads added nothing on S&I eval
  (0.741 vs 0.741), and n=45 cannot resolve differences below about 0.1.

## 2. Status of Chen as a test set
Chen labels and many model results have already been seen, including a speechocean762 extension (`all+so762` 0.832). Chen is therefore
a reused test set, not a fresh one. The paper must say so. All choices below are made on speechocean762 and S&I only.

## 2b. OpenEnded (main out-of-domain test for this protocol)
- Chen et al., SLT 2026 (arXiv 2609.15666), HF `yuwchen/OpenEnded`, CC BY 4.0. Open-response English practice speech, Mandarin L1.
- Only `human_test.csv` is used: 1000 utterances, 250 speakers, accuracy/fluency/prosody 1-5 from 3 raters plus their average.
  The Gemini-labelled train/dev splits are never used (not for training, selection or calibration). Test-only, never tuned on.
- Target: holistic = mean of the averaged Accuracy, Fluency, Prosody (as suggested by Dr Banno); per-dimension results secondary.
- Audio: only the 1000 test WAVs, extracted from the remote zip; stored in ~/openended, outside git.
- ASR: faster-whisper `small`, beam 5, condition_on_previous_text=False, language en (same settings as the Chen main run).
- Construct differs from S&I (delivery-focused analytic scores vs holistic proficiency); the paper must say so.

## 3. Features
- Phone posteriors: `facebook/wav2vec2-lv-60-espeak-cv-ft` (Apache-2.0, 1.26 GB), frozen, restricted to the fixed en-us inventory in
  `src/pron/g2p.py` plus blank and renormalised.
- Canonical phones: espeak-ng en-us (`espeakng-loader` 0.2.4), stress removed.
- Alignment-free GOP (`src/pron/gop.py`): CTC forward-backward over the canonical sequence; per-phone occupancy-weighted margin against
  the best competing phone; 18 utterance statistics.
- Canonical source: speechocean762 prompt text; S&I and Chen Whisper-small ASR (the same transcripts as the main models).
- Known weakness: ASR text is what the recogniser heard, and it tends to normalise errors, so GOP may understate them. For Chen the
  audio and ASR also contain examiner speech.
- No 60 s cap: audio and transcript must cover the same speech. S&I is processed per file against that file's transcript, then
  aggregated to the response weighted by phone count. Chen uses the full recording.
- S&I audio stays on this Mac. Features stay outside git.

## 4. Pronunciation head
- Inputs: the GOP statistics, excluding `n_phones` and `n_frames`.
- Trained on speechocean762 train only (2500 utterances), with an 80/20 speaker-disjoint split for early stopping (seed 0, 3 seeds averaged).
- Targets: accuracy, fluency, prosodic, total. Test split (2500) is scored once; report PCC per target, with Spearman alongside.
- Head type (ridge vs small MLP) is chosen on the speaker-disjoint validation split only.
- DONE 2026-11-26 (before freezing, no S&I/Chen/OpenEnded data touched): `scripts/pron_head.py`, 16 features. Test PCC / Spearman:
  accuracy 0.692 / 0.638 (ridge), fluency 0.741 / 0.676 (MLP), prosodic 0.732 / 0.678 (ridge), total 0.727 / 0.665 (MLP).
  These heads are fixed from here on (`~/sandi-pron/heads.pkl`).

## 5. Fusion and ablation
Standardise + RidgeCV stack fitted on S&I dev only, applied unchanged elsewhere (`scripts/fusion.py` recipe).
Towers: T text (Qwen), W WavLM, F fluency, P pronunciation (head outputs).

| Config | Towers | Role |
|---|---|---|
| reference | T+W+F | baseline for H1 and H2 |
| headline | T+W+F+P | H1, H2 |
| leave out T | W+F+P | ablation |
| leave out W | T+F+P | ablation |
| leave out F | T+W+P | ablation |
| P alone | P | ablation |

The full grid runs on S&I eval. On Chen only the runs in sec. 7 are allowed.

## 6. Metrics and claim rule
- S&I part level (n=1200): Spearman and RMSE, with test-taker cluster-bootstrap 95% CIs (`scripts/cluster_boot.py`).
- S&I official SLA eval (overall, n=300, `scoring-tools/run-scripts/run-sla-scoring.sh`, dev-fitted calibration): RMSE and Spearman.
  Challenge reference points 0.364 (top) and 0.444 (baseline) are **overall-level RMSE**, so they are comparable only with this row.
- Chen: Spearman (raw prediction vs IELTS band, primary), then mapping-A RMSE, bias, within +-0.5 and +-1.
- Claim rule: "better" or "worse" only if the paired bootstrap 95% CI of the Spearman difference excludes 0; otherwise "comparable".
  H1 uses the test-taker bootstrap.

## 7. Chen budget: at most 3 pre-registered runs, each scored once
1. `chen-pron-R1-headline`: T+W+F+P vs T+W+F (H2).
2. `chen-pron-R2-alone`: P alone vs Qwen.
3. `chen-pron-R3-text-pron`: T+P vs Qwen.

No tuning on Chen. Any further run is a logged deviation and is reported as exploratory.

## 8. Error analysis
By score band, by part (S&I P1/P3/P4/P5, Chen IELTS 1/2/3) and by response length (duration and word-count bins, plus partial Spearman
controlling for words). Chen cells are small and are descriptive only.

## 9. What we will NOT claim
- No IELTS Pronunciation-criterion score: Chen has one overall band per recording unless per-criterion bands are confirmed.
- No S&I pronunciation validity: S&I has holistic scores only.
- No claim that GOP measures pronunciation in spontaneous speech beyond its speechocean762 read-aloud validation.
- No claim about L1 groups or fairness: S&I has no L1 labels, and speechocean762 is Mandarin-L1 with half children.
- No claim of operational readiness or equivalence to official IELTS scoring.

## 7b. OpenEnded runs (pre-registered, each scored once; n=1000, speaker-cluster bootstrap by user_id)
1. `oe-R1-pron-alone`: mean of the so762 head outputs (accuracy, fluency, prosodic) vs holistic target. No S&I involved.
2. `oe-R2-audio`: S&I-fitted stack W+F vs W+F+P (no text; needs no Kaggle).
3. `oe-R3-headline`: S&I-fitted stack T+W+F vs T+W+F+P (T = Qwen on OpenEnded small-ASR, run on Kaggle; OpenEnded is open data).
Primary metric Spearman; claim rule as sec. 6 with the speaker-cluster bootstrap. No mapping (different scale).

## 10. Decisions (resolved 2026-11-26 by Alemger)
- S&I extraction scope: dev + eval only (stack fitted on dev; head trained on speechocean762, so train audio is not needed).
- Stack input: the 4 head outputs only (accuracy, fluency, prosodic, total), not raw GOP statistics.
- Long recordings (Chen, any long file): processed in 30 s windows (extractor default), results combined.

## Deviation log
(none yet)

## Results log
- 2026-11-26, S&I (H1), `scripts/pron_fusion.py` -> `results/pron/si_fusion.json`. GOP extracted on 8,825 dev+eval files (0 failed),
  aggregated to responses by phone count; stack fitted on the 876 dev responses that have all inputs (as in the audio protocol), scored once
  on S&I eval (n=1200). Spearman / RMSE: reference T+W+F 0.741 / 0.494; headline T+W+F+P 0.743 / 0.492; W+F+P 0.705; T+F+P 0.721;
  T+W+P 0.744; P alone 0.545 / 0.622. H1: +0.002 [-0.000, +0.005] (test-taker cluster bootstrap) -> comparable (null, as expected in sec. 1).
- 2026-11-27, OpenEnded (sec. 7b), `scripts/pron_eval_oe_chen.py` -> `results/pron/oe_runs.json`. n=1000 test responses, 250 speakers
  (speaker-cluster bootstrap, 2000). Target = mean of averaged Accuracy, Fluency, Prosody. Each run scored once.
  R1 P alone (mean of so762 accuracy/fluency/prosodic heads): Spearman 0.438 [0.375, 0.499].
  R2 W+F 0.664 [0.609, 0.714]; W+F+P 0.679 [0.627, 0.726]; diff +0.015 [+0.009, +0.023] -> better.
  Descriptive only (not pre-registered): raw audio head W alone 0.682 [0.630, 0.729], i.e. the S&I-fitted fluency weights do not help here.
  R3 pending (Qwen on Kaggle).
- 2026-11-27, Chen (sec. 7), same script -> `results/pron/chen_runs.json`, n=45, paired bootstrap 2000.
  R1 T+W+F 0.820 [0.669, 0.901] vs T+W+F+P 0.764 [0.561, 0.884]: -0.056 [-0.159, +0.003] -> comparable (H2 not supported).
  R2 P alone 0.627 [0.381, 0.791] vs Qwen 0.799: -0.172 [-0.325, -0.055] -> worse.
  R3 T+P 0.769 [0.564, 0.890] vs Qwen: -0.030 [-0.081, +0.008] -> comparable.
- 2026-11-28, OpenEnded per dimension (secondary, sec. 2b) -> `results/pron/oe_per_dim.json`, speaker bootstrap. Matching so762 head vs
  S&I audio head W: Accuracy 0.307 [0.234, 0.376] vs 0.547; Fluency 0.607 [0.554, 0.657] vs 0.663; Prosody 0.170 [0.093, 0.245] vs 0.466.
  The read-speech pronunciation heads carry mostly a fluency signal on open responses; their accuracy/prosody heads transfer weakly.
- 2026-11-28, OpenEnded R3 (sec. 7b), `scripts/oe_r3.py` -> `results/pron/oe_r3.json`. T = Qwen on OE small-ASR, private Kaggle notebook
  `oe-r3-chen-noexam`, blind manifest (score column = 0 placeholder); n=1000, 250 speakers, scored once.
  R3 T+W+F 0.658 [0.605, 0.707] vs T+W+F+P 0.673 [0.622, 0.720]: +0.015 [+0.011, +0.019] -> better.
  Descriptive: Qwen alone 0.579 [0.520, 0.633], below the no-text stack W+F+P 0.679 (-0.100 [-0.147, -0.052]); adding text to W+F+P
  does not raise it (0.673). On this delivery-rated set the text scorer transfers worse than audio, unlike Chen.
