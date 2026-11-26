# Kaggle notebook cell (private notebook, GPU T4). oe-R3-headline (PROTOCOL_pronunciation_frozen.md sec. 7b):
# Qwen text score on OpenEnded test (open data), faster-whisper small ASR. Blind: manifest has no labels (score=0 placeholder).
# Inputs attached: private dataset oe-asr-data (oe_manifest_blind.csv + asr_oe_small.csv); dataset si-code; si-research Version 2 output.
# Download /kaggle/working/pred_oe.csv and put it at results/kaggle/pred_oe.csv on the Mac.
import glob, os, subprocess, sys

IN, OUT = '/kaggle/input', '/kaggle/working'
def one(p):
    h = sorted(glob.glob(f'{IN}/**/{p}', recursive=True))
    if len(h) != 1: raise SystemExit(f'expected one {p}, found {h}')
    return h[0]

code = os.path.dirname(one('predict.py'))
subprocess.run([sys.executable, f'{code}/predict.py', '--manifest', one('oe_manifest_blind.csv'), '--split', 'test',
                '--asr', one('asr_oe_small.csv'), '--adapter', os.path.dirname(one('qwen3b/adapter/adapter_config.json')),
                '--out', f'{OUT}/pred_oe.csv'], check=True, cwd=code)
print(open(f'{OUT}/pred_oe.csv').read().count('\n') - 1, 'rows written')
