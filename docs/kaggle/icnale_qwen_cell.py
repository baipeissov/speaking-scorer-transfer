# Kaggle notebook cell (private notebook, GPU T4). ICNALE T (PROTOCOL_icnale_frozen.md):
# Qwen text score on ICNALE-SM, mlx-whisper small ASR (deviation log). Blind: manifest has no labels (score=0 placeholder).
# Inputs attached: private dataset icnale-asr-data (icnale_manifest_blind.csv + asr_icnale_small.csv); dataset si-code; si-research Version 2 output.
# Download /kaggle/working/pred_icnale.csv and put it at results/kaggle/pred_icnale.csv on the Mac.
import glob, os, subprocess, sys

IN, OUT = '/kaggle/input', '/kaggle/working'
def one(p):
    h = sorted(glob.glob(f'{IN}/**/{p}', recursive=True))
    if len(h) != 1: raise SystemExit(f'expected one {p}, found {h}')
    return h[0]

code = os.path.dirname(one('predict.py'))
subprocess.run([sys.executable, f'{code}/predict.py', '--manifest', one('icnale_manifest_blind.csv'), '--split', 'test',
                '--asr', one('asr_icnale_small.csv'), '--adapter', os.path.dirname(one('qwen3b/adapter/adapter_config.json')),
                '--out', f'{OUT}/pred_icnale.csv'], check=True, cwd=code)
print(open(f'{OUT}/pred_icnale.csv').read().count('\n') - 1, 'rows written')
