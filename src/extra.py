"""Additional analyses (run after train.py and evaluate.py):
  1. example log-Mel spectrograms of a cry and of the strongest confusers (EDA)
  2. PCA of MFCC statistics and YAMNet embeddings + how well each feature type reveals the
     source dataset of a cry (quantifies the dataset bias)
  3. bootstrap 95 % confidence intervals of the main metrics (resampling recording groups)
  4. robustness to household noise: fold-0 test cries mixed with fold-0 negative windows
     at 20, 10, 5 and 0 dB SNR, scored by the fold-0 models
usage: python extra.py <figures_dir> <out_json>"""
import sys, json
from pathlib import Path
import numpy as np
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score
from common import CACHE, all_windows, SR
from features import build, mfcc_stats, logmel, yamnet

FIG, OUT = Path(sys.argv[1]), Path(sys.argv[2])
plt.rcParams.update({"font.size": 10, "axes.labelsize": 10, "axes.titlesize": 10, "legend.fontsize": 9,
                     "xtick.labelsize": 9, "ytick.labelsize": 9, "font.family": "serif",
                     "font.serif": ["Times New Roman", "DejaVu Serif"]})
clips, X, cw = all_windows()
y = clips.label.values[cw]; src = clips.source.values[cw]; cat = clips.category.values[cw]
grp = clips.group.values[cw]; fold = clips.fold.values[cw]
rng = np.random.default_rng(0)
res = {}

# ---------------------------------------------------------------- 1. spectrograms
import librosa
ex = {"Infant cry (Donate-a-cry)": "infant_cry", "Cat": "cat", "Laughing": "laughing", "Door, wood creaks": "door_wood_creaks"}
fig, axs = plt.subplots(1, 4, figsize=(7.0, 2.3), sharey=True)
for a, (title, c) in zip(axs, ex.items()):
    i = clips.index[clips.category == c][5]
    w = X[np.where(cw == i)[0][2]]
    S = librosa.power_to_db(librosa.feature.melspectrogram(y=np.asarray(w), sr=SR, n_fft=400, hop_length=160, n_mels=64), ref=np.max)
    a.imshow(S, origin="lower", aspect="auto", cmap="magma", extent=[0, 1, 0, 64], vmin=-70, vmax=0)
    a.set_title(title, fontsize=10); a.set_xlabel("Time (s)")
axs[0].set_ylabel("Mel band")
fig.tight_layout(); fig.savefig(FIG / "eda_spectrograms.png", dpi=300); plt.close(fig)

# ---------------------------------------------------------------- 2. PCA and source separability
F = {"MFCC statistics": np.asarray(build("mfcc")), "YAMNet embedding": np.asarray(build("yamnet"))}
grp_lbl = np.where(src == "donateacry", 0, np.where(y == 1, 1, 2))
names = ["Cry, Donate-a-cry", "Cry, ESC-50", "Other sounds, ESC-50"]
cols = ["#d62728", "#1f77b4", "#bbbbbb"]
idx = np.concatenate([rng.choice(np.where(grp_lbl == g)[0], n, replace=False) for g, n in ((0, 1500), (1, 360), (2, 1500))])
fig, axs = plt.subplots(1, 2, figsize=(7.0, 3.3))
for a, (fn, Fm) in zip(axs, F.items()):
    Z = PCA(2, random_state=0).fit_transform(StandardScaler().fit_transform(Fm))[idx]
    for g in (2, 0, 1):
        m = grp_lbl[idx] == g
        a.scatter(Z[m, 0], Z[m, 1], s=4 if g != 1 else 9, c=cols[g], label=names[g], alpha=0.6 if g == 2 else 0.8, lw=0)
    a.set_title(fn); a.set_xlabel("Principal component 1"); a.set_xticks([]); a.set_yticks([])
axs[0].set_ylabel("Principal component 2")
axs[1].legend(loc="best", markerscale=2.5)
fig.tight_layout(); fig.savefig(FIG / "pca_bias.png", dpi=300); plt.close(fig)

cry = y == 1
res["source_auc"] = {}
for fn, Fm in F.items():
    p = cross_val_predict(LogisticRegression(max_iter=3000, class_weight="balanced", C=0.1),
                          StandardScaler().fit_transform(Fm[cry]), (src[cry] == "ESC-50").astype(int),
                          groups=grp[cry], cv=GroupKFold(5), method="predict_proba")[:, 1]
    res["source_auc"][fn] = round(roc_auc_score((src[cry] == "ESC-50").astype(int), p), 3)
print("source AUC", res["source_auc"], flush=True)

# ---------------------------------------------------------------- 3. bootstrap confidence intervals
P = {m: np.load(CACHE / f"oof_{m}.npy") for m in ("svm", "rf", "cnn", "yamnet_lr")}
ug = np.unique(grp); gidx = {g: np.where(grp == g)[0] for g in ug}
esc = src == "ESC-50"
boot = {m: {"f1": [], "pr_auc": [], "pr_auc_esc": []} for m in P}
for b in range(500):
    sel = np.concatenate([gidx[g] for g in rng.choice(ug, len(ug), replace=True)])
    se = sel[esc[sel]]
    for m, p in P.items():
        boot[m]["f1"].append(f1_score(y[sel], p[sel] > 0.5))
        boot[m]["pr_auc"].append(average_precision_score(y[sel], p[sel]))
        boot[m]["pr_auc_esc"].append(average_precision_score(y[se], p[se]))
res["ci95"] = {m: {k: [round(float(np.percentile(v, 2.5)), 3), round(float(np.percentile(v, 97.5)), 3)] for k, v in d.items()}
               for m, d in boot.items()}
print("CI", res["ci95"], flush=True)

# ---------------------------------------------------------------- 4. noise robustness (fold 0)
te_pos = np.where((fold == 0) & (y == 1))[0]
te_neg = np.where((fold == 0) & (y == 0))[0]
svm, rf, lr = (joblib.load(CACHE / f"{m}_fold0.joblib") for m in ("svm", "rf", "yamnet_lr"))
import tensorflow as tf
cnn = tf.keras.models.load_model(CACHE / "cnn_fold0.keras")
yam = yamnet()
noise_pick = rng.choice(te_neg, len(te_pos), replace=True)
res["noise"] = {"n_windows": int(len(te_pos)), "snr_db": {}}
for snr in (None, 20, 10, 5, 0):
    mix = []
    for i, j in zip(te_pos, noise_pick):
        s = np.asarray(X[i], dtype=np.float32)
        if snr is not None:
            n = np.asarray(X[j], dtype=np.float32)
            k = np.sqrt((s ** 2).mean() / ((n ** 2).mean() * 10 ** (snr / 10) + 1e-12))
            s = s + k * n
            if np.abs(s).max() > 0.9:
                s = 0.9 * s / np.abs(s).max()
        mix.append(s)
    mix = np.stack(mix)
    Fm = np.stack([mfcc_stats(w) for w in mix])
    Fl = np.stack([logmel(w) for w in mix])[..., None]
    Fy = np.stack([yam(w)[1].numpy().mean(0) for w in mix])
    r = {"svm": svm.predict_proba(Fm)[:, 1], "rf": rf.predict_proba(Fm)[:, 1],
         "cnn": cnn.predict(Fl, batch_size=256, verbose=0).ravel(), "yamnet_lr": lr.predict_proba(Fy)[:, 1]}
    key = "clean" if snr is None else str(snr)
    res["noise"]["snr_db"][key] = {m: round(float((p > 0.5).mean()), 3) for m, p in r.items()}
    print("SNR", key, res["noise"]["snr_db"][key], flush=True)

lab = {"svm": "MFCC + SVM", "rf": "MFCC + Random Forest", "cnn": "log-Mel + small CNN", "yamnet_lr": "YAMNet + logistic regression"}
fig, ax = plt.subplots(figsize=(6.0, 3.4))
xs = ["clean", "20", "10", "5", "0"]
for (m, l), mk in zip(lab.items(), "osD^"):
    ax.plot(range(5), [res["noise"]["snr_db"][k][m] for k in xs], marker=mk, lw=2, label=l)
ax.set_xticks(range(5), ["clean", "20 dB", "10 dB", "5 dB", "0 dB"])
ax.set_xlabel("Signal-to-noise ratio of the cry against household noise"); ax.set_ylabel("Recall at threshold 0.5")
ax.set_ylim(0, 1.02); ax.grid(alpha=0.3); ax.legend(loc="lower left")
fig.tight_layout(); fig.savefig(FIG / "noise_robustness.png", dpi=300); plt.close(fig)
json.dump(res, open(OUT, "w"), indent=1)
print("done")
