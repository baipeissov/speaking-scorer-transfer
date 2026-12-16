# PROTOCOL: few-shot adaptation to a new test format (frozen before any run)

Written 2026-12-16, committed before any adapted prediction was computed. Changes after this commit go to the
Deviation log at the end.

## Question
The S&I-trained scorer transfers zero-shot with Spearman 0.38 (ICNALE) to 0.67 (OpenEnded). How many labelled responses
from the target format are needed to improve on that, if only the final linear combination is refitted and every
S&I-trained component (Qwen text scorer, WavLM-large head, fluency features, GOP pronunciation heads) stays frozen?

## What is already seen (honest disclosure)
Zero-shot results on ICNALE and OpenEnded, including per-feature-set Spearman values, are already published in the
paper and logged in `PROTOCOL_icnale_frozen.md` / `PROTOCOL_pronunciation_frozen.md`. This study is therefore
confirmatory only in the adaptation design below. Its numbers (k values, draws, models) are fixed here before running.

## Data (no new extraction, no S&I data beyond what is cached)
- **ICNALE-SM:** the 948 learners of `PROTOCOL_icnale_frozen.md`. Unit = speaker, with features = the mean over the speaker's
  4 recordings. Label = level code 1–4. Native speakers excluded.
- **OpenEnded human test:** the 1,000 responses used in O4. Label = mean of Accuracy, Fluency and Prosody. Group = `user_id`.
- **Chen:** n=45, too small for a learning curve. Leave-one-out only, descriptive, no claim.
- **Features (frozen S&I outputs):** T = Qwen raw prediction; W = WavLM-large60 head; F = the 8 `FLUENCY_COLS`; P = the
  `P_COLS` GOP heads (where available; rows missing P are dropped as in the earlier protocols).

## Models (all linear, fitted on the k target units only)
- **Z (zero-shot, reference):** T+W+F+P ridge stack fitted on S&I dev, as in the published runs. No target labels.
- **A (target-only):** RidgeCV (alphas 10^-3 … 10^3, 13 log-spaced; internal leave-one-out, as sklearn's RidgeCV default)
  on standardised [T, W, F, P], fitted on the k training units.
- **B (anchored):** as A but with Z's prediction added as one more feature. This lets the model keep the S&I weighting and
  correct it.
- Note: a monotone recalibration of Z alone cannot change Spearman, so it is not a model here.

## Design
- **k (training units):**
  - ICNALE (speakers): 10, 25, 50, 100, 200, 400.
  - OpenEnded (responses, grouped by speaker): 10, 25, 50, 100, 200, 400. Users are drawn in random order and all their
    responses added until at least k responses are in the training set.
- **Draws:** 200 random training draws per k (seed 0). Each draw is evaluated on all remaining units of that set (no overlap
  of speakers between training and test).
- **Per draw:** Spearman of Z, A and B on the held-out units, and the differences A−Z and B−Z on the same held-out units.
- **Reported per k:** the median Spearman of each model, the 2.5–97.5 percentiles over draws, and the share of draws in
  which B>Z.

## Claim rule
- At a given k, B (or A) is called **better** than zero-shot if the 2.5th percentile of the paired difference over the 200
  draws is above 0, **worse** if the 97.5th percentile is below 0, otherwise **comparable**. The interval reflects
  variation due to which units are labelled; it is not a population CI, and the paper will say so.
- **Primary quantity:** for each set, the smallest k at which B is "better" (k*). If none, report "no k ≤ 400".

## Expectations (stated before running)
- ICNALE: B better than Z from about k = 50–100; zero-shot is weak, and the label is a placement level, not a speaking rating.
- OpenEnded: smaller gains; B better only from k ≈ 100–200.
- A is worse than B at small k (10–25), because it has to learn the weights from scratch.

## Outputs
`scripts/fewshot.py` → `results/fewshot/fewshot.json` and `paper/fewshot_curve.pdf` (local results only; the figure is
summary-level). Results are logged in the table below, then the paper is updated (new subsection in Further test sets).

## Results log
| set | k* (B better) | notes |
|---|---|---|
| ICNALE (948) | none (k ≤ 400) | Z 0.39 at every k. B worse at k=10-50 (-0.11 to -0.06), comparable from 100; at k=400 B 0.391 vs Z 0.388 (+0.007 [-0.028, +0.030]). A same pattern. Expectation (better from 50-100) NOT met. |
| OpenEnded (1000) | 200 | Z 0.68. B -0.03 at k=10 (comparable), +0.02 at 100 (comparable), +0.032 [+0.003, +0.047] at 200, +0.040 [+0.017, +0.055] at 400 (better). A same from 200. Expectation (100-200) met. |
| Chen LOO (45) | descriptive | Z 0.70 (T+W+F+P stack), B leave-one-out 0.83. No claim (n=45). |

Run 2026-12-16, `scripts/fewshot.py` (200 draws/k, seed 0). Reading: refitting the final weights on target labels does not
help on ICNALE even with 400 labelled learners, so the weak ICNALE transfer is not a weighting/calibration problem. The
frozen S&I features carry no more information about ICNALE levels than the zero-shot stack already uses. On OpenEnded a
few hundred labels add a small, reliable gain (+0.03 to +0.04).

## Deviation log
(none)
