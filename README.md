# ielts-transfer

Does a speaking scorer trained on Speak & Improve 2025 transfer to IELTS-style speech (Chen, 2022)?

## Run order

| Step | Command | Where | Time |
|---|---|---|---|
| 0 | Register for S&I: researchdatasets.cambridge.org/datasets/speak-and-improve-corpus-2025 | browser | wait for approval |
| 1 | Download the 48 learner recordings + fill `data/chen/metadata.csv` (see `prepare_chen.py`) | laptop | ~2 h |
| 2 | `python scripts/prepare_chen.py` | laptop | 1 min |
| 3 | `python scripts/prepare_si.py --root <SI> --inspect`, then build the manifest | Colab/Kaggle | 10 min |
| 4 | `python scripts/asr.py` on both manifests | GPU | 2-4 h (resumable) |
| 5 | `python scripts/train_qwen.py` | GPU | 3-6 h |
| 6 | `python scripts/predict.py` on S&I eval, Chen (ASR), Chen (manual) | GPU | ~1 h |
| 7 | `python scripts/evaluate.py` on each prediction file | anywhere | 1 min |

Run scripts from the `scripts/` folder (or add it to `PYTHONPATH`).

## Rules this code follows
- The CEFR->IELTS map in `common.py` is fixed before any test result is seen. If the S&I README uses a different score scale, fix the anchors in step 3, before step 6.
- Chen is test-only. It is never used for training or model selection.
- The 30 official IELTS videos in the Chen corpus are excluded.

## S&I licence (read before publishing)
- Non-commercial research only. Do not use the data or trained models in any paid product.
- No sharing of the corpus or any part of it, including transcripts and per-utterance outputs, on GitHub or Hugging Face.
- Releasing trained models or derived data needs prior approval from CUP&A.
- Cite both papers and email researchdatasets@cambridge.org when the paper is out.
- LLMs must run locally (as here) or through APIs with no data retention.
