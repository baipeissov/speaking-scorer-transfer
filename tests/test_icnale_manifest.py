import csv, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
import numpy as np, pytest, soundfile as sf
import icnale_manifest as im


def make(root, stem, seconds):
    sf.write(root / f"{stem}.wav", np.zeros(int(16000 * seconds), dtype="float32"), 16000)


@pytest.fixture
def corpus(tmp_path):
    root = tmp_path / "SM"; root.mkdir()
    for topic in ("PTJ", "SMK"):
        for att in ("0", "1"):
            make(root, f"SM_JPN_{topic}{att}_001_B1_2", 60)
            make(root, f"SM_CHN_{topic}{att}_002_A2_0", 60)
    make(root, "SM_ENS_PTJ0_003_XX_0", 60)
    os.remove(root / "SM_CHN_SMK1_002_A2_0.wav")
    make(root, "SM_CHN_SMK1_002_A2_0", 3)          # too short -> unusable
    return root, tmp_path / "out"


def read(path):
    with open(path) as fh:
        return list(csv.DictReader(fh))


def test_manifest_is_blind_and_counts(corpus):
    root, out = corpus
    rows, levels, summary = im.build(str(root), str(out), min_dur=10)
    assert len(rows) == 9 and len(levels) == 3
    text = (out / "manifest.csv").read_text()
    for lv in ("B1_2", "A2_0", "XX_0"):
        assert lv not in text                       # no level in the manifest or the audio paths
    assert all(os.path.exists(r["audio_path"]) for r in read(out / "manifest.csv"))
    assert "speakers with fewer than 4 usable recordings: 2" in summary   # CHN (3 usable) and ENS (1)
    lv = {r["level"]: r for r in read(out / "labels" / "levels.csv")}
    assert lv["B1_2"]["level_code"] == "3" and lv["XX_0"]["is_native"] == "1"


def test_ids_are_reproducible(corpus, tmp_path):
    root, out = corpus
    a = im.build(str(root), str(out))[0]
    b = im.build(str(root), str(tmp_path / "out2"))[0]
    assert [r["recording_id"] for r in a] == [r["recording_id"] for r in b]


def test_unmatched_files_stop_the_run(corpus):
    root, out = corpus
    make(root, "weird_name", 60)
    with pytest.raises(SystemExit):
        im.build(str(root), str(out))
    assert "weird_name" in (out / "unmatched.txt").read_text()


def test_output_inside_repo_is_refused(corpus):
    root, _ = corpus
    with pytest.raises(SystemExit):
        im.build(str(root), os.path.join(im.repo_root(), "data", "icnale"))


def test_level_conflict_stops_or_is_flagged(corpus, tmp_path):
    root, out = corpus
    os.remove(root / "SM_JPN_SMK1_001_B1_2.wav")
    make(root, "SM_JPN_SMK1_001_B2_0", 60)
    with pytest.raises(SystemExit):
        im.build(str(root), str(out))
    _, levels, summary = im.build(str(root), str(tmp_path / "out3"), level_conflict="flag")
    lv = [r for r in levels if r["level"] == "CONFLICT"]
    assert len(lv) == 1 and lv[0]["is_native"] == 0 and lv[0]["level_code"] == ""
    assert "two different levels" in summary and "B2_0" not in summary
