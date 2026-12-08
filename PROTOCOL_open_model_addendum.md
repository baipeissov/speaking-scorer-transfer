# Addendum A to PROTOCOL_open_model_frozen.md (2026-12-08, before any O1-O4 output)

Proposed by Daniyal, accepted by Alem. Committed while S&I part-level GOP inputs were still being extracted; no open-model prediction
exists for any of O1-O4. Descriptive only; the primary comparison (open vs T+W+F, sec. 6) is unchanged.

Implementation note (not a change of method): O1-O4 use cached outputs of the same extractors the package calls (WavLM-large cap-60
.npz, fluency CSVs, src/pron/extract.py GOP with each set's frozen ASR transcripts). For S&I eval the GOP is recomputed per part
(files joined in file_id order), as predict_open.py would, because the earlier S&I GOP was per file. Script: scripts/open_eval.py.

Added comparisons, per set O1-O4, same bootstrap units and claim rule as sec. 6:
- (a) open W (total_W stack) vs S&I-trained W (large60 head) on the same WavLM-large features: effect of the labelled data alone
  (read speechocean762 vs spontaneous S&I) with the encoder fixed.
- (b) open W+F+P vs S&I-trained W+F (stack on S&I dev, no text): open data vs S&I data without the text model.
- (c) open primary vs 0: is the 95% CI above 0 on each set?
- (d) descriptive: open-model ablations W, F, P, W+F per set, to see whether the weight shifts from W towards F or P out of domain.
Expectation: (a) and (b) worse; (c) above 0 on O1, O2 and O4, uncertain on O3.

## Results log (O1-O4, scored once, 2026-12-08, scripts/open_eval.py -> results/open_model/open_runs.json)
Package hash checked (tar 0747dd79..., pkl 8b8f28c3...). No missing F/P inputs on any set.
| Run | n | open (95% CI) | T+W+F | open - T+W+F | (a) open W vs S&I W | (b) open vs S&I W+F |
|---|---|---|---|---|---|---|
| O1 S&I eval | 1200 | 0.452 [0.379, 0.517] | 0.752 | -0.300 [-0.362, -0.242] worse | 0.482 vs 0.729, worse | 0.452 vs 0.726, worse |
| O2 Chen | 45 | 0.394 [0.084, 0.623] | 0.729 | -0.335 [-0.517, -0.172] worse | 0.380 vs 0.564, comparable | 0.394 vs 0.628, worse |
| O3 ICNALE | 948 | 0.324 [0.268, 0.376] | 0.376 | -0.052 [-0.090, -0.011] worse | 0.299 vs 0.379, worse | 0.324 vs 0.358, comparable |
| O4 OpenEnded | 1000 | 0.537 [0.472, 0.596] | 0.672 | -0.135 [-0.183, -0.090] worse | 0.555 vs 0.700, worse | 0.537 vs 0.686, worse |
(c) CI above 0 on all four sets. (d) Ablations (Spearman W / F / P / W+F; OM-z): O1 0.48/0.24/0.28/0.48, 0.48; O2 0.38/0.42/0.23/0.37,
0.46; O3 0.30/0.15/0.26/0.30, 0.33; O4 0.56/0.32/0.31/0.57, 0.56. W carries the open model out of domain too; P adds little.
Frozen expectation (0.3-0.55, worse than T+W+F everywhere, O3 lowest) met on every point.
