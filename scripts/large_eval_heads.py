import numpy as np, torch, sys, os
sys.path.insert(0, os.path.dirname(__file__))
from train_audio_head import AudioHead, predict

def ens(name, X):
    ms = []
    for s in range(3):
        sd = torch.load(f"results/audio/head_{name}_s{s}.pt", map_location="cpu")
        m = AudioHead(sd["layer_w"].shape[0], sd["net.1.weight"].shape[1] // 2, hidden=sd["net.1.weight"].shape[0]); m.load_state_dict(sd); ms.append(m)
    return np.mean([predict(m, X) for m in ms], 0)

