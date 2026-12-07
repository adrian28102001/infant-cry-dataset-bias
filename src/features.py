"""Feature extraction for the three branches (MFCC statistics, log-Mel, YAMNet)."""
import time
import numpy as np
import librosa
from common import SR, CACHE, all_windows

N_MFCC, N_MELS = 20, 64


def mfcc_stats(w):
    m = librosa.feature.mfcc(y=w, sr=SR, n_mfcc=N_MFCC, n_fft=512, hop_length=160)
    return np.concatenate([m.mean(1), m.std(1)]).astype(np.float32)


def logmel(w):
    s = librosa.feature.melspectrogram(y=w, sr=SR, n_fft=400, hop_length=160, n_mels=N_MELS)
    return librosa.power_to_db(s, ref=1.0, top_db=80.0).astype(np.float32)


_yam = None


def yamnet():
    global _yam
    if _yam is None:
        import os
        from common import ROOT
        os.environ.setdefault("TFHUB_CACHE_DIR", str(ROOT / "data" / "tfhub"))  # %TEMP% gets cleaned
        import tensorflow_hub as hub
        _yam = hub.load("https://tfhub.dev/google/yamnet/1")
    return _yam


def yamnet_embed(w):
    scores, emb, _ = yamnet()(w)
    return emb.numpy().mean(0), scores.numpy().mean(0)


def build(name):
    f = CACHE / f"feat_{name}.npy"
    if f.exists():
        return np.load(f, mmap_mode="r")
    _, X, _ = all_windows()
    t = time.time()
    if name == "mfcc":
        F = np.stack([mfcc_stats(w) for w in X])
    elif name == "logmel":
        F = np.stack([logmel(w) for w in X])
    elif name == "yamnet":
        E, S = zip(*(yamnet_embed(w) for w in X))
        F = np.stack(E).astype(np.float32)
        np.save(CACHE / "feat_yamnet_scores.npy", np.stack(S).astype(np.float32))
    np.save(f, F)
    print(name, F.shape, f"{time.time() - t:.0f}s", flush=True)
    return F


if __name__ == "__main__":
    import sys
    for n in sys.argv[1:] or ["mfcc", "logmel", "yamnet"]:
        build(n)
