# Protocol: L2-ARCTIC validation of the GOP features (FROZEN 2026-11-28)

Status: frozen before any L2-ARCTIC audio was processed. Exploratory validation of the pronunciation tower
(PROTOCOL_pronunciation_frozen.md); changes nothing there. Changes after this commit go to the Deviation log.

## Data
L2-ARCTIC v5.0 (Zhao et al., Interspeech 2018), CC BY-NC 4.0, obtained from TAMU; stored in ~/l2arctic, never redistributed.
Only the hand-annotated subset: 24 speakers (6 L1s), about 150 read sentences each (`annotation/*.TextGrid`).

## Label
Per utterance: phone error rate (PER) = phones annotated as substitution, deletion or addition / canonical phones, from the
`phones` tier (an interval label with commas = error). Silence and empty labels excluded. Utterances with <5 canonical phones dropped.

## Features (unchanged, no fitting on L2-ARCTIC)
Same extractor (`src/pron/extract.py`), same model, same G2P from the sentence prompt (`transcript/*.txt`). The so762 heads
(`~/sandi-pron/heads.pkl`) applied unchanged.

## Analyses (each run once)
1. Primary: Spearman(gop_mean, PER), utterance level; speaker-cluster bootstrap (2000) 95% CI. Expected sign negative;
   expectation stated in advance: rho <= -0.3.
2. Secondary: Spearman(P_accuracy head, PER); speaker level (n=24): Spearman(mean gop_mean, mean PER).
3. Descriptive: per-L1 mean PER and mean gop_mean.
No phone-level detection metrics (our G2P inventory differs from the ARPAbet annotation; would need a mapping) - possible later, logged.

## Deviation log
(none yet)

## Results log
- 2026-11-28, `scripts/l2arctic_check.py` -> `results/pron/l2arctic.json`. 3,599 annotated utterances, 24 speakers, 0 extraction failures,
  mean PER 0.156. Deviation (procedural only): Safari auto-unpacked the outer archive, so speaker zips were taken from that folder.
  1. Primary: Spearman(gop_mean, PER) = -0.324 [-0.429, -0.198] (speaker bootstrap) -> expected sign; meets the stated rho <= -0.3 at the
     point estimate, the CI upper end does not.
  2. P_accuracy head vs PER: -0.271 [-0.386, -0.137]. Speaker level (n=24): -0.535.
  3. By L1 (mean PER / mean gop_mean): Vietnamese 0.242/-0.536 (most errors, lowest GOP), Spanish 0.170/-0.295, Mandarin 0.165/-0.337,
     Hindi 0.147/-0.189, Arabic 0.112/-0.317, Korean 0.099/-0.226.
