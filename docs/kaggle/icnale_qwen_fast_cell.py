# Kaggle cell (private notebook, GPU T4 x2): ICNALE text scores, same method as scripts/predict.py
# (log p of each of the 8 grid answers, probability-weighted expectation), but:
#  - the 8 candidates are scored in ONE right-padded batch per recording (same quantities; causal attention means padding
#    after a candidate does not change its logits);
#  - two shards, one per GPU, run in parallel;
#  - results appended every 50 rows -> resumable after a session drop; progress printed.
# Inputs: icnale-asr-input (icnale_manifest_blind.csv, asr_icnale_small.csv), si-code (predict.py, train_qwen.py), si-research v2.
# Re-run this cell after a disconnect: finished rows are skipped. Output: /kaggle/working/pred_icnale.csv
import glob, os, subprocess, sys, time
IN, OUT = '/kaggle/input', '/kaggle/working'
def one(p):
    h = sorted(glob.glob(f'{IN}/**/{p}', recursive=True))
    if len(h) != 1: raise SystemExit(f'expected one {p}, found {h}')
    return h[0]
CODE = os.path.dirname(one('train_qwen.py'))
MAN, ASR = one('icnale_manifest_blind.csv'), one('asr_icnale_small.csv')
ADP = os.path.dirname(one('qwen3b/adapter/adapter_config.json'))

WORKER = r'''
import json, os, sys
import numpy as np, pandas as pd, torch
sys.path.insert(0, sys.argv[1]); from train_qwen import build_prompt
code, man, asr, adp, shard, nsh, out = sys.argv[1:8]; shard, nsh = int(shard), int(nsh)
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
GRID = [x / 2 for x in range(4, 12)]
m = pd.read_csv(man, dtype={"id": str}); m = m[m.split == "test"].merge(pd.read_csv(asr, dtype={"id": str}), on="id")
m["text"] = m.transcript_asr.fillna(""); m = m.iloc[shard::nsh]
done = set(pd.read_csv(out, dtype={"id": str}).id) if os.path.exists(out) else set()
m = m[~m.id.isin(done)]
print(f"shard {shard}: {len(m)} to do, {len(done)} done", flush=True)
cfg = json.load(open(os.path.join(adp, "adapter_config.json")))
tok = AutoTokenizer.from_pretrained(adp)
bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.float16)
base = AutoModelForCausalLM.from_pretrained(cfg["base_model_name_or_path"], quantization_config=bnb, device_map={"": 0})
model = PeftModel.from_pretrained(base, adp).eval()
cand = [tok(json.dumps({"score": g}), add_special_tokens=False)["input_ids"] for g in GRID]
pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
buf, n = [], 0
def flush():
    global buf
    if buf:
        pd.DataFrame(buf).to_csv(out, mode="a", header=not os.path.exists(out), index=False); buf = []
for r in m.itertuples():
    t_ids = tok(r.text, add_special_tokens=False)["input_ids"][:900]
    P = tok(build_prompt(tok, tok.decode(t_ids)), add_special_tokens=False)["input_ids"]
    L = max(len(c) for c in cand)
    ids = torch.tensor([P + c + [pad] * (L - len(c)) for c in cand], device="cuda:0")
    att = torch.tensor([[1] * (len(P) + len(c)) + [0] * (L - len(c)) for c in cand], device="cuda:0")
    with torch.no_grad():
        lp = torch.log_softmax(model(input_ids=ids, attention_mask=att).logits[:, len(P) - 1:-1].float(), -1)
    logps = [lp[k, torch.arange(len(c)), torch.tensor(c)].sum().item() for k, c in enumerate(cand)]
    p = np.exp(np.array(logps) - max(logps)); p /= p.sum()
    buf.append({"id": r.id, "score": r.score, "scale": r.scale, "pred_si": float((p * np.array(GRID)).sum()),
                "pred_si_argmax": GRID[int(p.argmax())]})
    n += 1
    if n % 50 == 0:
        flush(); print(f"shard {shard}: {n}/{len(m)}", flush=True)
flush(); print(f"shard {shard}: finished", flush=True)
'''
open(f'{OUT}/worker.py', 'w').write(WORKER)
procs = []
for s in range(2):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(s))
    log = open(f'{OUT}/shard{s}.log', 'a')
    procs.append(subprocess.Popen([sys.executable, f'{OUT}/worker.py', CODE, MAN, ASR, ADP, str(s), '2', f'{OUT}/part{s}.csv'],
                                  env=env, stdout=log, stderr=subprocess.STDOUT))
while any(p.poll() is None for p in procs):
    time.sleep(120)
    n = sum(max(0, open(f'{OUT}/part{s}.csv').read().count('\n') - 1) for s in range(2) if os.path.exists(f'{OUT}/part{s}.csv'))
    print(time.strftime('%H:%M'), f'{n}/4400 done', flush=True)
for s, p in enumerate(procs):
    if p.returncode: print(open(f'{OUT}/shard{s}.log').read()[-3000:]); raise SystemExit(f'shard {s} failed')
import pandas as pd
d = pd.concat([pd.read_csv(f'{OUT}/part{s}.csv', dtype={'id': str}) for s in range(2)]).drop_duplicates('id')
d.to_csv(f'{OUT}/pred_icnale.csv', index=False); print(len(d), 'rows written -> pred_icnale.csv')
