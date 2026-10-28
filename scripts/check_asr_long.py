#!/usr/bin/env python3
"""Structure-only check of an ASR csv (id, transcript_asr, duration_s): token counts vs the 900-token cut-off and
repetition-loop flags. Prints counts and ids only, never transcript text.

  .venv/bin/python scripts/check_asr_long.py data/asr_chen_turbo.csv
"""
import csv, sys
from collections import Counter
from transformers import AutoTokenizer

TOK = "mlx-community/Qwen2.5-3B-Instruct-4bit"  # same tokenizer as Qwen2.5-3B-Instruct
LIMIT = 900


LOOP_MIN = 15  # a 4-gram repeated this often is a decoding loop, not speech


def loop_score(words, n=4):
    """Highest count of any single word 4-gram (hallucination loops give hundreds)."""
    return max(Counter(tuple(words[i:i + n]) for i in range(len(words) - n + 1)).values(), default=0)


def main(path):
    tok = AutoTokenizer.from_pretrained(TOK)
    rows = list(csv.DictReader(open(path)))
    out = []
    for r in rows:
        t = r["transcript_asr"]
        out.append((r["id"], len(tok(t)["input_ids"]), len(t.split()), loop_score(t.lower().split())))
    over = [o for o in out if o[1] > LIMIT]
    loops = [o for o in out if o[3] >= LOOP_MIN]
    print(f"{path}: {len(rows)} recordings; tokens min/median/max = "
          f"{min(o[1] for o in out)}/{sorted(o[1] for o in out)[len(out)//2]}/{max(o[1] for o in out)}")
    print(f"over {LIMIT} tokens (truncated): {len(over)}  ids: {[o[0] for o in over]}")
    print(f"repetition-loop flag (a 4-gram repeated >= {LOOP_MIN} times): {len(loops)}  "
          f"{[(o[0], o[3]) for o in loops]}")


if __name__ == "__main__":
    main(sys.argv[1])
