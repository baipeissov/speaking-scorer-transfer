# Protocol DRAFT: pronunciation tower (NOT FROZEN)

Status: draft for review, 2026-11-18. No pronunciation feature has been extracted from S&I or Chen. This file freezes nothing.
Before any Chen run it must be reviewed, renamed `PROTOCOL_pronunciation_frozen.md` and committed. It extends the audio, multicorpus and
own-model protocols and changes none of them.

## 1. Hypotheses
- H1: adding pronunciation features improves S&I eval over text+WavLM+fluency (reference: fusion variant `all`, part-level Spearman 0.741).
- H2: the gain carries over to Chen (reference: `all`, Spearman 0.820, n=45).
- A null result on either is a valid, reportable outcome.
- Expectation stated in advance: H1 small gain or null; H2 "comparable". The speechocean762 WavLM heads added nothing on S&I eval
  (0.741 vs 0.741), and n=45 cannot resolve differences below about 0.1.

## 2. Status of Chen as a test set
Chen labels and many model results have already been seen, including a speechocean762 extension (`all+so762` 0.832). Chen is therefore
a reused test set, not a fresh one. The paper must say so. All choices below are made on speechocean762 and S&I only.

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

## 10. Open decisions before freezing
- S&I extraction scope: all train responses, or only dev + eval (the stack is fitted on dev, and the head trains on speechocean762, so
  train audio may not be needed).
- Whether head outputs alone or head outputs + raw GOP statistics enter the stack.
- Memory limit for long Chen recordings (forward-backward scales with frames x phones).

## Deviation log
(not applicable until frozen)
