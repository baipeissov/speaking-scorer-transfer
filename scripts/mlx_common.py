"""Shared prompt/grid for the local MLX (Apple Silicon) scorer. Same prompt as train_qwen.py."""
GRID = [x / 2 for x in range(4, 12)]  # 2.0 .. 5.5, S&I part scores
MAX_WORDS = 650                       # ~900 tokens, as --max-transcript-tokens in train_qwen.py
BASE = "mlx-community/Qwen2.5-3B-Instruct-4bit"

SYSTEM = (
    "You are an expert examiner of spoken English. You read a transcript of a "
    "learner's spoken response and give one holistic proficiency score on the "
    "CEFR-aligned scale from 2.0 to 5.5 where 2=A2, 3=B1, 4=B2, 5=C1 (half points allowed). "
    'Reply with JSON only, e.g. {"score": 3.5}.'
)


def messages(transcript):
    t = " ".join(transcript.split()[:MAX_WORDS])
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": f"Transcript:\n{t}"}]
