# Speaking-scorer transfer

Does an automatic speaking-proficiency scorer trained on one test format work on another?
We train on the **Speak & Improve Corpus 2025** (S&I; Knill et al., 2025) and test zero-shot on three
other formats: IELTS-style learner speech (**Chen, 2022**, EdUHK), **ICNALE** Spoken Monologues and
**OpenEnded**.

Paper (draft): **https://baipeissov.github.io**

This repo holds the **code and the frozen analysis protocols only**. It contains no S&I data, transcripts,
per-response outputs or trained models (see *Licences* below).

## Main results (Spearman, zero-shot)

| Scorer (trained on S&I) | S&I eval (part level) | Chen (n=45) | ICNALE-SM (n=948) | OpenEnded |
|---|---|---|---|---|
| Text: Qwen2.5-3B QLoRA on ASR transcripts | 0.71 | 0.80 | 0.38 | 0.58 |
| Text + WavLM + fluency (ridge stack) | 0.75 | 0.73 | 0.38 | 0.67 |
| Open model (trained on speechocean762 only) | 0.45 | 0.39 | 0.32 | 0.54 |
| BERT grader baseline | 0.60 | 0.46 | – | – |

95% CIs, mapped IELTS metrics, per-part and per-band errors, and the full set of comparisons are given in the paper and in the
protocol results logs.

## How the analysis was run

Every target-set analysis was **pre-registered**: a `PROTOCOL_*_frozen.md` file was committed before any
predictions on that set were seen. Any later change is logged in that file's *Deviation log* and labelled post hoc.

| Protocol | Covers |
|---|---|
| `PROTOCOL_chen_frozen.md` | Text scorer → Chen (IELTS); S&I → IELTS score mapping |
| `PROTOCOL_audio_frozen.md`, `PROTOCOL_wavlm_large_frozen.md` | WavLM audio heads, fluency features, fusion |
| `PROTOCOL_multicorpus_frozen.md`, `PROTOCOL_pronunciation_frozen.md` | speechocean762, GOP pronunciation features |
| `PROTOCOL_own_frozen.md` | Own audio + fluency model trained from scratch |
| `PROTOCOL_icnale_frozen.md` | ICNALE Spoken Monologue |
| `PROTOCOL_l2arctic_frozen.md` | L2-ARCTIC check |
| `PROTOCOL_open_model_frozen.md` (+ `_addendum.md`) | Open-data model (speechocean762 only) |

Commit hashes cited in the protocols predate history rewrites (2026-12-14, 2026-12-18) that changed only commit
metadata (e-mails, message trailers). `docs/commit_hash_map.md` maps each old hash to its new one.

## Code layout

- `scripts/`: pipeline and analyses (one script per step; names follow the protocols)
  - S&I preparation: `prepare_si.py`, `asr_to_parts.py`
  - Text scorer: `train_qwen.py`, `predict.py` (GPU), `calibrate.py`, `kaggle_post.py`
  - Chen: `convert_chen_handoff.py`, `asr_chen_small.py`, `evaluate.py`, `per_part.py`, `mapping_d.py`
  - Audio and fusion: `extract_wavlm.py`, `fluency_features.py`, `train_audio_head.py`, `fusion.py`, `compare_models.py`, `cluster_boot.py`
  - ICNALE: `icnale_manifest.py`, `icnale_eval.py`, `icnale_label_source.py`
  - Open model: `scripts/open_model/` (training and prediction), `open_eval.py` (evaluation)
  - Figures: `plot_chen.py`, `plot_overview.py`
- `src/pron/`: GOP pronunciation feature extraction
- `tests/`: `python -m pytest tests`
- `docs/kaggle/`: Kaggle notebook cells used for GPU scoring
- `paper/`: LaTeX source

Run scripts from the repo root, e.g. `.venv/bin/python scripts/evaluate.py ...`. Data is expected under `data/`,
which is not tracked.

### S&I → IELTS mapping

S&I scores (2.0–5.5) are mapped to the Cambridge English Scale as `CES = 20*s + 80` (an integer score is the start of a
level; mapping A, the main mapping). They are then mapped piecewise-linearly to IELTS through the Cambridge anchors
5.0=154 … 7.5=191 (Cambridge Assessment English, 2019). The comparison is broad, not exact, so **Spearman on raw
predictions is the primary metric**. Mapping C (+85; the pre-specified mapping in `scripts/common.py`), B (+90) and D
(IELTS–CEFR bands) are reported as sensitivity rows.

## Getting the data

None of the data is redistributed here. Get each corpus from its owner:
- **S&I Corpus 2025:** Cambridge University Press & Assessment, doi:10.17863/CAM.114333 (licence required)
- **Chen (2022):** corpus.eduhk.hk/english_speaking/ (learner recordings only; the official IELTS videos are excluded)
- **ICNALE:** language.sakura.ne.jp/icnale/ (registration; Spoken Monologue only)
- **OpenEnded:** Chen et al., arXiv:2609.15666
- **speechocean762:** openslr.org/101 (CC BY 4.0)

## Licences and data handling

- S&I is licensed for **non-commercial research only**. No part of the corpus is shared here (audio, transcripts or
  per-response outputs), and **no model trained on S&I is released**.
- The `.gitignore` is an allowlist: only code, protocols and paper source are tracked.
- S&I audio was processed only on the author's machine. S&I ASR transcripts were scored in private Kaggle notebooks
  with the corpus lead's agreement; this is disclosed in the paper.
- Only the open model, trained solely on CC BY data (speechocean762), may be released, separately.

## Licence

The code in this repository is released under the MIT License (see `LICENSE`). The licence covers the code only. It does not cover any corpus, transcript, rating or model: each dataset keeps its own licence (see above).

## Citation

If you use this work, please cite the paper (see the site above) and both S&I references: the dataset
(doi:10.17863/CAM.114333) and Knill et al., SLaTE 2025 (doi:10.21437/SLaTE.2025-34).

## Contact

Alemger Baipeissov · see the paper for contact details.
