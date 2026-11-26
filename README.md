# ielts-transfer

Does a speaking scorer trained on Speak & Improve Corpus 2025 (S&I) transfer zero-shot to IELTS-style speech (Chen, 2022)?

The Chen analysis is fixed in `PROTOCOL_chen_frozen.md` (commit "frozen before Chen"). Changes after that commit are logged there as deviations.

## Pipeline

| Step | Command | Where |
|---|---|---|
| 1 | `python scripts/prepare_si.py --root <SI> --inspect`, then build the manifest (`data/si_manifest.csv`, `si_files.csv`, `si_asr.jsonl`) | local |
| 2 | `python scripts/asr_to_parts.py --asr data/si_asr.jsonl --files data/si_files.csv --out data/asr_si_parts.csv` (shipped Whisper-small transcripts, joined to part-level responses) | local |
| 3 | `python scripts/train_qwen.py --manifest ... --asr data/asr_si_parts.csv --out qwen3b --epochs 2` | GPU (Kaggle T4 x2, ~4 h) |
| 4 | `python scripts/predict.py --split dev|eval ... --overall` on S&I, then `python scripts/kaggle_post.py` (calibration fitted on dev, applied to eval, evaluation) | GPU + local |
| 5 | Chen: `python scripts/convert_chen_handoff.py` -> `data/chen_manifest.csv` | local |
| 6 | Chen ASR: faster-whisper `small`, beam 5, `condition_on_previous_text=False`, on the Mac (CPU) -> `data/asr_chen_small.csv` | local |
| 7 | Upload only `chen_manifest.csv` + `asr_chen_small.csv` to the private Kaggle dataset; `python scripts/predict.py --split test --asr asr_chen_small.csv --adapter <adapter> ...` -> `pred_chen.csv` (raw predictions) | GPU |
| 8 | `python scripts/evaluate.py --pred pred_chen.csv --name chen` | local |

Run scripts from the project root with the project venv (`.venv/bin/python scripts/...`); `predict.py` imports `build_prompt` from `train_qwen.py`, so keep both in one folder on Kaggle. A local MLX baseline (5k-subset LoRA) is in `predict_mlx.py` / `mlx_prepare.py` / `overnight.sh`.

## Rules this code follows
- The S&I -> IELTS map in `scripts/common.py` is frozen: S&I -> Cambridge English Scale `CES = 20*s + 85`, then piecewise linear through the Cambridge anchors (IELTS 5.0=154 ... 7.5=191), linear extrapolation outside. Dr Knill (2026-10-29) clarified that an integer S&I score is the start of a level, so the paper reports A (+80, `evaluate.py --mapping A`) as the corrected main mapping; C (+85) is kept as pre-specified, B (+90) and D (IELTS-CEFR bands, `scripts/mapping_d.py`) as sensitivity rows. Source: Cambridge Assessment English, "Comparing scores to IELTS: B2 First and C1 Advanced" (2019): overall scores only, broad comparability only, no rows below 5.0. Spearman on raw predictions is therefore the primary metric.
- Chen is test-only. It is never used for training, calibration or model selection. Chen predictions are raw: no calibration.
- Only the 48 learner recordings of the Chen corpus are used; the 30 official IELTS videos are excluded.
- The S&I-side models are trained and evaluated on ASR transcripts (the shipped Whisper-small output); Chen's main ASR run uses Whisper small as well.

## S&I licence (read before publishing)
- Non-commercial research only. Do not use the data or trained models in any paid product.
- No sharing of the corpus or any part of it, including transcripts and per-utterance outputs, on GitHub or Hugging Face. This repo's `.gitignore` is an allowlist (code and protocol only); keep it that way.
- Releasing trained models or derived data needs prior approval from CUP&A. No adapters are released.
- Cite both papers (doi 10.17863/CAM.114333 and 10.21437/SLaTE.2025-34) and email researchdatasets@cambridge.org when the paper is out.
- LLMs must run locally or through APIs with no data retention; private Kaggle notebooks were used with Dr Knill's OK and are disclosed in the paper.
