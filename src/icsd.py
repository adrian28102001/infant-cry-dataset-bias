"""Independent test on the ICSD dataset (Liu et al.), test split only, never used for training.

ICSD gives the exact start and end of every cry and every snore. Two parts are used:
  real   - 82 real recordings from the Internet (43 with crying, 39 with snoring)
  synth  - 1,000 synthetic 10 s clips: cry or snore events mixed into background sounds
The fold-0 models of train.py (trained on 80 % of Donate-a-cry + ESC-50; also the equal-bandwidth
models of the BANDLIMIT=1 run) are applied without any
change. Each clip is cut into the same 1 s windows with 0.5 s hop. A window is a cry window when at
least 0.5 s of it is covered by crying, a no-cry window when none of it is, and is skipped otherwise.
Events: cry annotations closer than 1 s are merged into episodes; an episode is detected when an alarm
(threshold, 3 of the last 4 windows) is active in a window that overlaps it; every alarm that starts
in a window touching no episode is a false alarm.
usage: python icsd.py <figures_dir> <out_json>"""
import sys, json, time, os
from pathlib import Path
import numpy as np
import pandas as pd
import librosa
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import average_precision_score, precision_recall_fscore_support
from common import ROOT, SR, WIN, HOP, windows
from features import mfcc_stats, logmel, yamnet

FIG, OUT = Path(sys.argv[1]), Path(sys.argv[2])
plt.rcParams.update({"font.size": 10, "axes.labelsize": 10, "axes.titlesize": 10, "legend.fontsize": 9,
                     "xtick.labelsize": 9, "ytick.labelsize": 9, "font.family": "serif",
                     "font.serif": ["Times New Roman", "DejaVu Serif"]})
ICSD = ROOT / "data" / "icsd" / "raw"
C, CBL = ROOT / "cache", ROOT / "cache_bl"
FEAT = C / "icsd_feats.npz"


def load(path, bl):
    if bl:
        y, _ = librosa.load(path, sr=8000, mono=True); y = librosa.resample(y, orig_sr=8000, target_sr=SR)
    else:
        y, _ = librosa.load(path, sr=SR, mono=True)
    peak = np.max(np.abs(y)) if len(y) else 0.0
    if peak > 0:
        y = 0.9 * y / peak
    return np.pad(y, (0, max(0, WIN - len(y))))


def clip_table():
    rows = []
    for part, meta, folder in (("real", "real_strong_test.tsv", "real_strong_test"),
                               ("synth", "synth_strong_test.tsv", "synth_strong_test")):
        m = pd.read_csv(ICSD / "metadata" / "test" / meta, sep="\t")
        for fn, g in m.groupby("filename"):
            cry = g[g.event_label == "Infantcry"][["onset", "offset"]].values.tolist()
            rows.append(dict(part=part, file=str(ICSD / "audio" / "test" / folder / fn), cry=sorted(cry),
                             kind="cry" if "Infantcry" in fn else "snoring"))
    return pd.DataFrame(rows)


clips = clip_table()
# ------------------------------------------------------------------ features (cached; clip by clip, low memory)
if not FEAT.exists():
    yam = yamnet(); t = time.time()
    F = {k: [] for k in ("mfcc", "logmel", "yam", "yamsc", "yam_bl", "mfcc_bl", "clip", "start")}
    for c, r in clips.iterrows():
        for bl in (False, True):
            W = windows(load(r.file, bl))
            if bl:
                F["yam_bl"] += [yam(w)[1].numpy().mean(0) for w in W]
                F["mfcc_bl"] += [mfcc_stats(w) for w in W]
            else:
                for w in W:
                    s, e, _ = yam(w)
                    F["yam"].append(e.numpy().mean(0)); F["yamsc"].append(s.numpy().mean(0)[20])
                F["mfcc"] += [mfcc_stats(w) for w in W]; F["logmel"] += [logmel(w) for w in W]
                F["clip"] += [c] * len(W); F["start"] += list(np.arange(len(W)) * HOP / SR)
        if c % 100 == 0:
            print("clip", c, len(clips), f"{time.time() - t:.0f}s", flush=True)
    np.savez(FEAT, **{k: np.array(v, np.float32) for k, v in F.items()})
F = np.load(FEAT)
cid, st = F["clip"].astype(int), F["start"]

# ------------------------------------------------------------------ window labels
cover = np.zeros(len(cid))
for i, (c, s) in enumerate(zip(cid, st)):
    for on, off in clips.cry[c]:
        cover[i] += max(0.0, min(off, s + 1) - max(on, s))
lab = np.where(cover >= 0.5, 1, np.where(cover == 0, 0, -1))

# ------------------------------------------------------------------ predictions
import tensorflow as tf
P = {}
P["svm"] = joblib.load(C / "svm_fold0.joblib").predict_proba(F["mfcc"])[:, 1]
P["rf"] = joblib.load(C / "rf_fold0.joblib").predict_proba(F["mfcc"])[:, 1]
P["cnn"] = tf.keras.models.load_model(C / "cnn_fold0.keras").predict(F["logmel"][..., None], batch_size=256, verbose=0).ravel()
P["yamnet_lr"] = joblib.load(C / "yamnet_lr_fold0.joblib").predict_proba(F["yam"])[:, 1]
P["yamnet_zero"] = F["yamsc"]
P["yamnet_lr_bl"] = joblib.load(CBL / "yamnet_lr_fold0.joblib").predict_proba(F["yam_bl"])[:, 1]
P["svm_bl"] = joblib.load(CBL / "svm_fold0.joblib").predict_proba(F["mfcc_bl"])[:, 1]
NAMES = {"svm": "MFCC + SVM", "rf": "MFCC + Random Forest", "cnn": "log-Mel + small CNN",
         "yamnet_lr": "YAMNet + logistic regression", "yamnet_zero": "Pretrained YAMNet (direct class score)",
         "svm_bl": "MFCC + SVM, 4 kHz audio", "yamnet_lr_bl": "YAMNet + LR, 4 kHz audio"}


def episodes(cry):
    ep = []
    for on, off in cry:
        if ep and on - ep[-1][1] < 1.0:
            ep[-1][1] = max(ep[-1][1], off)
        else:
            ep.append([on, off])
    return ep


def event_metrics(p, part, t, k=3, n=4):
    det, tot, fa, delays, neg_sec, fa_snore = 0, 0, 0, [], 0.0, 0
    for c in np.where(clips.part == part)[0]:
        idx = np.where(cid == c)[0]; s = st[idx]
        a = (np.convolve((p[idx] > t).astype(int), np.ones(n, int))[:len(idx)] >= k).astype(int)
        ep = episodes(clips.cry[c]); dur = s[-1] + 1
        neg_sec += dur - sum(off - on for on, off in ep)
        touch = np.array([any(min(off, x + 1) > max(on, x) for on, off in ep) for x in s])
        onset = np.diff(np.concatenate([[0], a])) == 1
        f = int(np.sum(onset & ~touch)); fa += f
        fa_snore += f if clips.kind[c] == "snoring" else 0
        for on, off in ep:
            tot += 1
            hit = np.where((a == 1) & (s < off) & (s + 1 > on))[0]
            if len(hit):
                det += 1; delays.append(max(0.0, s[hit[0]] + 1 - on))
    return dict(missed_pct=round(100 * (1 - det / tot), 1), episodes=tot, fa=fa, fa_h=round(fa / (neg_sec / 3600), 2),
                fa_snoring=fa_snore, neg_hours=round(neg_sec / 3600, 2),
                delay_s=round(float(np.median(delays)), 2) if delays else None)


res = {"clips": {p: int((clips.part == p).sum()) for p in ("real", "synth")}, "models": {}}
for part in ("real", "synth"):
    w = (clips.part.values[cid] == part) & (lab >= 0)
    res[f"windows_{part}"] = {"cry": int((lab[w] == 1).sum()), "no_cry": int((lab[w] == 0).sum()),
                              "skipped": int(((clips.part.values[cid] == part) & (lab < 0)).sum())}
for m, p in P.items():
    r = {"name": NAMES[m]}
    for part in ("real", "synth"):
        w = (clips.part.values[cid] == part) & (lab >= 0)
        pr, rc, f1, _ = precision_recall_fscore_support(lab[w], p[w] > 0.5, average="binary", zero_division=0)
        r[part] = dict(pr_auc=round(average_precision_score(lab[w], p[w]), 3),
                       precision=round(pr, 3), recall=round(rc, 3), f1=round(f1, 3),
                       events={f"t{t}": event_metrics(p, part, t) for t in (0.5, 0.7, 0.9)})
    res["models"][m] = r
    print(m, {pt: {k: v for k, v in r[pt].items() if k != "events"} for pt in ("real", "synth")},
          r["real"]["events"]["t0.9"], r["synth"]["events"]["t0.9"], flush=True)

# ------------------------------------------------------------------ figure: PR-AUC on the two ICSD parts
main = ["svm", "rf", "cnn", "yamnet_zero", "yamnet_lr"]
fig, ax = plt.subplots(figsize=(6.4, 3.4))
x = np.arange(len(main)); wd = 0.38
for i, (part, lbl) in enumerate((("real", "ICSD real recordings"), ("synth", "ICSD synthetic mixtures"))):
    v = [res["models"][m][part]["pr_auc"] for m in main]
    b = ax.bar(x + (i - 0.5) * wd, v, wd, label=lbl)
    ax.bar_label(b, fmt="%.2f", fontsize=8, padding=1)
ax.set_xticks(x, [NAMES[m].replace(" + ", "\n+ ").replace(" (direct", "\n(direct") for m in main], fontsize=8)
ax.set_ylabel("PR-AUC (window level)"); ax.set_ylim(0, 1.08); ax.grid(axis="y", alpha=0.3); ax.legend(loc="upper left")
fig.tight_layout(); fig.savefig(FIG / "icsd_prauc.png", dpi=300); plt.close(fig)
json.dump(res, open(OUT, "w"), indent=1)
print("done")
