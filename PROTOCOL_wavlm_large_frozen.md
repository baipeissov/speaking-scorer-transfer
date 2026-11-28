# Protocol: WavLM-large audio tower (FROZEN 2026-11-28)

Status: frozen before any WavLM-large feature was extracted. Extends PROTOCOL_audio_frozen.md and PROTOCOL_pronunciation_frozen.md;
changes neither. Changes after this commit go to the Deviation log.

## Question
Does a larger frozen encoder (microsoft/wavlm-large, 24 layers) improve the audio tower over wavlm-base-plus, in domain and out of domain?

## Fixed design (identical to `final` base-plus head except the encoder)
- Same responses: S&I train first 3000, dev 876 (+ rest as extracted), eval 1200 (same seeded prefixes); Chen 45; OpenEnded test 1000.
- Same features: per-layer mean/std statistics, 60 s cap, `scripts/extract_wavlm.py --cap 60`.
- Same head and training (`train_audio_head.py` defaults: hidden 256, lr 1e-3, wd 1e-2, dropout 0.2, 3 seeds), selected on S&I dev only.
- Same S&I-dev ridge stacks (audio, W+F, T+W+F, W+F+P) as before, with the large head output replacing the base-plus one.

## Runs (each scored once)
- L1 S&I eval: large head vs base-plus head (test-taker cluster bootstrap).
- L2 OpenEnded: large head alone and W+F+P stack vs base-plus versions (speaker bootstrap).
- L3 Chen (reused test set, secondary): large head alone, T+W+F vs base-plus versions.
Claim rule: paired bootstrap 95% CI of the Spearman difference excludes 0.
Expectation stated in advance: small in-domain gain (<= +0.03); out of domain comparable.

## Side run (ASR robustness, descriptive)
OpenEnded transcribed again with faster-whisper `medium` (same settings otherwise) -> ~/openended/asr_oe_medium.csv, for a later
sensitivity check of R3. No model choice depends on it.

## Deviation log
(none yet)

## Results log
- 2026-11-28, `scripts/large_eval.py` -> `results/audio/large_runs.json`. Extraction and head training as frozen (dev best 0.738/0.735/0.738).
  L1 S&I eval (n=1200): base-plus 0.707 vs large 0.729, +0.022 [+0.007, +0.037] (test-taker bootstrap) -> better.
  L2 OpenEnded (n=1000, speaker bootstrap): W 0.682 vs 0.700, +0.018 [+0.001, +0.035] -> better; W+F+P 0.679 vs 0.691, +0.012 [-0.005, +0.029] -> comparable.
  L3 Chen (n=45): W 0.502 vs 0.564, +0.063 [-0.010, +0.155] -> comparable; T+W+F 0.820 vs 0.729, -0.090 [-0.234, +0.010] -> comparable.
  Expectation (small in-domain gain, comparable out of domain) met in domain; OpenEnded audio-alone gain slightly beyond expectation.
