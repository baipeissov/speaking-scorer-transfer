"""QLoRA fine-tune Qwen to score transcripts on the S&I scale.

    pip install "transformers>=4.44" peft bitsandbytes accelerate datasets
    python scripts/train_qwen.py --manifest data/si_manifest.csv \
        --asr data/asr_si_parts.csv --out runs/qwen3b
(one row per part response; build asr_si_parts.csv with scripts/asr_to_parts.py)

Default base model is Qwen2.5-3B-Instruct: trains on a free Colab T4 in a
few hours. 7B is better but ~3x slower; only switch if time allows.
The model is trained ONLY on S&I train and selected ONLY on S&I dev.
The Chen test set is never touched here.
"""
import argparse
import json
import random

import numpy as np
import pandas as pd
import torch

SYSTEM = (
    "You are an expert examiner of spoken English. You read a transcript of a "
    "learner's spoken response and give one holistic proficiency score on the "
    "CEFR-aligned scale from 2.0 to 5.5 where 2=A2, 3=B1, 4=B2, 5=C1 (half points allowed). "
    'Reply with JSON only, e.g. {"score": 3.5}.'
)


def build_prompt(tok, transcript):
    msgs = [{"role": "system", "content": SYSTEM},
            {"role": "user", "content": f"Transcript:\n{transcript}"}]
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


def load_split(manifest, asr, split):
    m = pd.read_csv(manifest, dtype={"id": str})
    a = pd.read_csv(asr, dtype={"id": str})
    df = m[m["split"] == split].merge(a, on="id")
    df = df[df["transcript_asr"].fillna("").str.strip() != ""]
    return df.reset_index(drop=True)


def main(args):
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import (AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig,
                              Trainer, TrainingArguments)

    random.seed(0); np.random.seed(0); torch.manual_seed(0)
    tok = AutoTokenizer.from_pretrained(args.base)
    tok.pad_token = tok.pad_token or tok.eos_token

    train = load_split(args.manifest, args.asr, "train")
    dev = load_split(args.manifest, args.asr, "dev")
    print(f"train {len(train)}  dev {len(dev)}")

    def encode(df):
        out = []
        for t, s in zip(df["transcript_asr"], df["score"]):
            t_ids = tok(t, add_special_tokens=False)["input_ids"][: args.max_transcript_tokens]
            prompt = build_prompt(tok, tok.decode(t_ids))
            target = json.dumps({"score": float(s)}) + tok.eos_token
            p = tok(prompt, add_special_tokens=False)["input_ids"]
            y = tok(target, add_special_tokens=False)["input_ids"]
            out.append({"input_ids": p + y, "labels": [-100] * len(p) + y})
        return out

    train_ds, dev_ds = encode(train), encode(dev.sample(min(len(dev), 400), random_state=0))

    def collate(batch):
        n = max(len(b["input_ids"]) for b in batch)
        ids = torch.full((len(batch), n), tok.pad_token_id)
        lab = torch.full((len(batch), n), -100)
        att = torch.zeros((len(batch), n), dtype=torch.long)
        for i, b in enumerate(batch):
            L = len(b["input_ids"])
            ids[i, :L] = torch.tensor(b["input_ids"]); lab[i, :L] = torch.tensor(b["labels"]); att[i, :L] = 1
        return {"input_ids": ids, "labels": lab, "attention_mask": att}

    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                             bnb_4bit_compute_dtype=torch.float16, bnb_4bit_use_double_quant=True)
    model = AutoModelForCausalLM.from_pretrained(args.base, quantization_config=bnb, device_map="auto")
    model = prepare_model_for_kbit_training(model)
    model = get_peft_model(model, LoraConfig(
        r=16, lora_alpha=32, lora_dropout=0.05, task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))
    model.print_trainable_parameters()

    targs = TrainingArguments(
        output_dir=args.out, num_train_epochs=args.epochs, learning_rate=2e-4,
        per_device_train_batch_size=4, gradient_accumulation_steps=4,
        per_device_eval_batch_size=4, fp16=True, logging_steps=20,
        eval_strategy="steps", eval_steps=200, save_steps=200, save_total_limit=2,
        load_best_model_at_end=True, metric_for_best_model="eval_loss",
        warmup_steps=50, lr_scheduler_type="cosine", report_to="none",
        gradient_checkpointing=True, remove_unused_columns=False, seed=0,
    )
    import glob
    resume = bool(glob.glob(f"{args.out}/checkpoint-*"))  # pick up after a cut session
    Trainer(model=model, args=targs, train_dataset=train_ds, eval_dataset=dev_ds,
            data_collator=collate).train(resume_from_checkpoint=resume or None)
    model.save_pretrained(f"{args.out}/adapter")
    tok.save_pretrained(f"{args.out}/adapter")
    print(f"saved adapter to {args.out}/adapter (do NOT publish weights without CUP&A approval)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--asr", required=True)
    ap.add_argument("--base", default="Qwen/Qwen2.5-3B-Instruct")
    ap.add_argument("--out", default="runs/qwen3b")
    ap.add_argument("--epochs", type=float, default=2)
    ap.add_argument("--max-transcript-tokens", type=int, default=900)
    main(ap.parse_args())
