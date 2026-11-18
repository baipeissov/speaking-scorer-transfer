# Kaggle notebook cell (private notebook, GPU T4). Post-hoc sensitivity: Chen transcripts with examiner
# sentences removed. Raw predictions only; same adapter, prompt, truncation and metrics as the main run.
# Inputs attached to the notebook:
#   - private dataset with chen_manifest.csv + asr_chen_small_noexam.csv
#   - private dataset with predict.py, train_qwen.py, evaluate.py, common.py
#   - output of notebook si-research, Version 2 (contains qwen3b/adapter)
import glob, json, os, subprocess, sys

IN = os.environ.get('KAGGLE_INPUT', '/kaggle/input')
OUT = os.environ.get('KAGGLE_OUT', '/kaggle/working')


def one(pattern):
    hits = sorted(glob.glob(f'{IN}/**/{pattern}', recursive=True))
    if len(hits) != 1:
        raise SystemExit(f'expected exactly one {pattern}, found {hits}')
    return hits[0]


manifest = one('chen_manifest.csv')
asr = one('asr_chen_small_noexam.csv')
adapter = os.path.dirname(one('qwen3b/adapter/adapter_config.json'))
code = os.path.dirname(one('predict.py'))
pred = f'{OUT}/pred_chen_noexam.csv'

subprocess.run([sys.executable, f'{code}/predict.py', '--manifest', manifest, '--split', 'test', '--asr', asr,
                '--adapter', adapter, '--out', pred], check=True, cwd=code)
subprocess.run([sys.executable, f'{code}/evaluate.py', '--pred', pred, '--name', 'chen_noexam_mapA',
                '--mapping', 'A', '--outdir', OUT], check=True, cwd=code)

r = json.load(open(f'{OUT}/chen_noexam_mapA_metrics.json'))
p, ci = r['point'], r['ci95']
print(f"n={p['n']}  Spearman(raw)={r['spearman_unmapped']:.3f}  CI={ci['spearman'][0]:.3f}..{ci['spearman'][1]:.3f}")
print(f"mapping A: RMSE={p['rmse']:.3f}  bias={p['bias']:+.3f}  within0.5={p['within_0.5']:.1%}  within1={p['within_1.0']:.1%}")
