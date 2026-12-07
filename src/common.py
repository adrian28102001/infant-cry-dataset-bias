"""Shared data loading and windowing for the cry-detection experiment.

Every model uses exactly the same windows and the same fold assignment,
which is the basic condition for a fair comparison.
"""
from pathlib import Path
import hashlib
import numpy as np
import pandas as pd
import librosa

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
import os
# BANDLIMIT=1: every clip is first reduced to 8 kHz sampling (content below 4 kHz only), so that
# all sources share the bandwidth of the Donate-a-cry phone recordings (bias-control experiment)
BANDLIMIT = os.environ.get("BANDLIMIT") == "1"
CACHE = ROOT / ("cache_bl" if BANDLIMIT else "cache")
CACHE.mkdir(exist_ok=True)

SR = 16000          # samples per second (YAMNet format)
WIN = SR            # 1 s window
HOP = SR // 2       # 0.5 s hop -> a new decision every half second

HARD_NEG = ["cat", "dog", "laughing", "coughing", "sneezing", "breathing",
            "snoring", "door_wood_creaks", "door_wood_knock", "footsteps",
            "vacuum_cleaner", "washing_machine", "clock_alarm"]


def list_clips():
    """Return a table of clips: path, label (1 cry / 0 no cry), source, group, fold, category."""
    rows = []
    esc = DATA / "ESC-50-master"
    meta = pd.read_csv(esc / "meta" / "esc50.csv")
    for r in meta.itertuples():
        rows.append(dict(path=str(esc / "audio" / r.filename),
                         label=int(r.category == "crying_baby"),
                         source="ESC-50", category=r.category,
                         group=f"esc-{r.src_file}", fold=int(r.fold) - 1))
    dac = DATA / "donateacry-corpus-master" / "donateacry_corpus_cleaned_and_updated_data"
    for p in sorted(dac.rglob("*.wav")):
        uuid = p.name[:36]
        # all clips from one app installation stay in the same fold
        fold = int(hashlib.md5(uuid.encode()).hexdigest(), 16) % 5
        rows.append(dict(path=str(p), label=1, source="donateacry",
                         category="infant_cry", group=f"dac-{uuid}", fold=fold))
    return pd.DataFrame(rows)


def load(path):
    if BANDLIMIT:
        y, _ = librosa.load(path, sr=8000, mono=True)
        y = librosa.resample(y, orig_sr=8000, target_sr=SR)
    else:
        y, _ = librosa.load(path, sr=SR, mono=True)
    peak = np.max(np.abs(y)) if len(y) else 0.0
    if peak > 0:                      # loudness normalisation (peak)
        y = 0.9 * y / peak
    if len(y) < WIN:
        y = np.pad(y, (0, WIN - len(y)))
    return y


def windows(y):
    n = 1 + (len(y) - WIN) // HOP
    return np.stack([y[i * HOP:i * HOP + WIN] for i in range(n)])


def all_windows(audio=True):
    """Waveform windows for every clip, cached on disk.
    The audio array (~1.5 GB) is memory-mapped, so it is read from disk on demand."""
    fx, fc = CACHE / "windows_X.npy", CACHE / "windows_clip.npy"
    clips = list_clips()
    if not fc.exists():
        X, cid = [], []
        for p in clips.path:
            w = windows(load(p))
            X.append(w.astype(np.float32)); cid.append(np.full(len(w), len(cid)))
        np.save(fx, np.concatenate(X)); np.save(fc, np.concatenate(cid)); del X
    cid = np.load(fc)
    return clips, (np.load(fx, mmap_mode="r") if audio else None), cid
