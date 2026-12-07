"""Run the whole experiment in order, from the raw audio to every table and figure of the article.
A step is skipped when its output already exists, so an interrupted run can be restarted.
usage: python run_all.py"""
import os, sys, shutil, subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SRC, RES = ROOT / "src", ROOT / "results"
MODELS = ["svm", "rf", "cnn", "yamnet_lr"]


def step(out, args, bandlimit=False):
    if out and Path(out).exists():
        print("skip (done):", " ".join(args), flush=True)
        return
    env = dict(os.environ, BANDLIMIT="1" if bandlimit else "0")
    print(">>", "BANDLIMIT=1" if bandlimit else "", " ".join(args), flush=True)
    subprocess.run([sys.executable, *args], cwd=SRC, env=env, check=True)


for d in ("main", "bandlimited", "icsd"):
    (RES / d).mkdir(parents=True, exist_ok=True)

for bl, sub, cache in ((False, "main", "cache"), (True, "bandlimited", "cache_bl")):
    step(ROOT / cache / "feat_yamnet.npy", ["features.py"], bl)                        # windows + 3 feature types
    for m in MODELS:                                                                    # 5-fold out-of-fold predictions
        step(ROOT / cache / f"oof_{m}.npy", ["train.py", m], bl)
        shutil.copy(ROOT / cache / f"train_{m}.json", RES / sub)                        # selected hyperparameters
    step(RES / sub / "eval.json", ["evaluate.py", str(RES / sub), str(RES / sub / "eval.json")], bl)   # Tables 1-2
step(RES / "main" / "extra.json", ["extra.py", str(RES / "main"), str(RES / "main" / "extra.json")])  # probe, PCA, bootstrap
step(RES / "main" / "prevalence.json", ["prevalence.py", str(RES / "main" / "prevalence.json")])     # 2 % prevalence
step(RES / "icsd" / "icsd.json", ["icsd.py", str(RES / "icsd"), str(RES / "icsd" / "icsd.json")])    # Table 3
subprocess.run([sys.executable, str(ROOT / "compare.py")], check=True)
