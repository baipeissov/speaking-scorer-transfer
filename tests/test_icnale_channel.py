import csv, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
import numpy as np, pytest, soundfile as sf
import icnale_channel as ch
import icnale_manifest as im

SR = 44100


def tone(freqs, seconds=2.0):
    t = np.arange(int(SR * seconds)) / SR
    return sum(np.sin(2 * np.pi * f * t) for f in freqs).astype("float32") / len(freqs)


def test_band_energy_narrow_vs_wide():
    narrow = ch.band_energy(tone([300, 1000, 2500]), SR)
    wide = ch.band_energy(tone([300, 1000, 6000]), SR)
    assert narrow["frac_above_4000"] < 1e-3 and narrow["rolloff999_hz"] < 3400
    assert 0.2 < wide["frac_above_4000"] < 0.5 and wide["rolloff99_hz"] > 4000


def test_run_groups_and_writes_outside_repo(tmp_path):
    rows = []
    for spk, freqs in (("PAK_095", [500, 6000]), ("CHN_001", [500, 2000])):
        sid = im.neutral_id(spk, "S")
        p = tmp_path / f"{sid}_PTJ1.wav"
        sf.write(p, tone(freqs), SR)
        rows.append({"recording_id": f"{sid}_PTJ1", "speaker_id": sid, "country": spk[:3], "topic": "PTJ",
                     "attempt": "1", "audio_path": str(p), "duration_s": "2.00", "usable": 1})
    man = tmp_path / "manifest.csv"
    im.write_csv(str(man), rows)
    res, summary = ch.run(str(man), str(tmp_path / "out" / "channel.csv"), group="PAK:90-100", workers=1)
    g = {r["group"]: r for r in res}
    assert set(g) == {"PAK:90-100", "other"}
    assert g["PAK:90-100"]["frac_above_4000"] > 0.1 > g["other"]["frac_above_4000"]
    assert g["other"]["sample_rate"] == SR and "PAK:" in summary
    with pytest.raises(SystemExit):
        ch.run(str(man), os.path.join(im.repo_root(), "x.csv"))
