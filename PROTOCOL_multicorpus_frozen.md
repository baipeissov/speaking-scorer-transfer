# Protocol: adding speechocean762 pronunciation/fluency heads to the audio+fusion scorer (FROZEN when committed)

Written 2026-11-09, after `PROTOCOL_audio_frozen.md` results were known (Chen `all` = 0.820, Qwen 0.799). Committed BEFORE any speechocean762 head
output is produced for Chen. Extends, does not replace, the audio protocol (same Chen set, rules, metrics and claim rule; Qwen is the reference).

## Models (all trained without Chen)
- Corpus: speechocean762 (OpenSLR 101, CC BY 4.0), official train/test split; 5000 read-aloud utterances, Mandarin-L1 speakers (half children).
- Features: the same frozen WavLM-base-plus per-layer mean/std statistics (`scripts/so762_extract.py`).
- Heads (`scripts/so762_heads.py`): one per target (accuracy, fluency, prosodic, total), the audio-head architecture with hidden 256, lr 3e-4,
  dropout 0.2 (the S&I-chosen values, not re-tuned); trained on 80% of train speakers, early stopping on the other 20% (speaker-disjoint, seed 0),
  3 seeds averaged. Test-split Spearman (computed once): accuracy 0.68, fluency 0.80, prosodic 0.79, total 0.72. Applied zero-shot to S&I eval
  they reach about 0.3 (exploratory, S&I only).
- Fusion (`scripts/fusion_mc.py`): same standardise + RidgeCV stack fitted on S&I dev only; variants `all` (reference), `so762` (the four head
  scores only), `all+so762` (**pre-declared headline**).
## Comparisons on Chen (n=45)
`all+so762` vs `all` and vs Qwen; `so762` alone vs Qwen; the four head scores individually (Spearman only). Claim rule as in the audio protocol.
## Expectation stated in advance
S&I eval showed no gain from the heads (`all+so762` 0.741 vs `all` 0.741), so the expected Chen verdict is "comparable". The heads are read-speech
pronunciation/fluency models; the Chen recordings are spontaneous and may include interlocutor speech. No pronunciation claim will be made from Chen
(no pronunciation labels there).
## Deviation log
(empty at freeze)
