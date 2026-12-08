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
