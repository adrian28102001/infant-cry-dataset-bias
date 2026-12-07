"""Window-level and event-level evaluation of the out-of-fold predictions.
usage: python evaluate.py <figures_dir> <out_json>"""
import sys, json
from pathlib import Path
import numpy as np
from sklearn.metrics import precision_recall_fscore_support, average_precision_score, precision_recall_curve
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from common import CACHE, all_windows, HARD_NEG

FIG, OUT = Path(sys.argv[1]), Path(sys.argv[2])
plt.rcParams.update({"font.size": 10, "axes.labelsize": 10, "axes.titlesize": 10, "legend.fontsize": 9,
                     "xtick.labelsize": 9, "ytick.labelsize": 9, "font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"]})
clips, _, cw = all_windows(audio=False)
y = clips.label.values[cw]
MODELS = {"svm": "MFCC + SVM", "rf": "MFCC + Random Forest", "cnn": "log-Mel + small CNN",
          "yamnet_lr": "YAMNet + logistic regression"}
P = {m: np.load(CACHE / f"oof_{m}.npy") for m in MODELS}
# direct class score: YAMNet's own AudioSet class "Baby cry, infant cry" (index 20), no training on our data
P["yamnet_zero"] = np.load(CACHE / "feat_yamnet_scores.npy")[:, 20]
MODELS["yamnet_zero"] = "Pretrained YAMNet (direct class score)"

neg_clips = clips.index[clips.label == 0].values
pos_clips = clips.index[clips.label == 1].values
dur = np.bincount(cw)                 # windows per clip
clip_sec = 1 + 0.5 * (dur - 1)
H_neg = clip_sec[neg_clips].sum() / 3600
starts = np.concatenate([[0], np.cumsum(dur)[:-1]])


def alarms(p, t, k, n):
    a = (p > t).astype(int)
    if n == 1:
        return a
    c = np.convolve(a, np.ones(n, int))[:len(a)]
    return (c >= k).astype(int)


def events(p, t, k, n):
    fa, fa_cat, missed, delays, missed_esc = 0, {}, 0, [], 0
    for c in range(len(clips)):
        a = alarms(p[starts[c]:starts[c] + dur[c]], t, k, n)
        ev = int(np.sum(np.diff(np.concatenate([[0], a])) == 1))
        if clips.label[c] == 0:
            fa += ev
            if ev:
                fa_cat[clips.category[c]] = fa_cat.get(clips.category[c], 0) + ev
        else:
            if ev == 0:
                missed += 1
                missed_esc += int(clips.source[c] == "ESC-50")
            else:
                delays.append(1 + 0.5 * int(np.argmax(a)))
    return dict(fa=fa, fa_h=round(fa / H_neg, 2), missed_pct=round(100 * missed / len(pos_clips), 1),
                missed_esc_pct=round(100 * missed_esc / 40, 1),
                delay_s=round(float(np.mean(delays)), 2) if delays else None, fa_cat=fa_cat)


res = {"n_windows": int(len(y)), "n_pos_windows": int(y.sum()), "n_clips": int(len(clips)),
       "n_pos_clips": int(len(pos_clips)), "neg_hours": round(H_neg, 3), "models": {}}
esc_cry = (clips.source.values[cw] == "ESC-50") & (y == 1)
dac = clips.source.values[cw] == "donateacry"
for m, name in MODELS.items():
    p = P[m]
    pr, rc, f1, _ = precision_recall_fscore_support(y, p > 0.5, average="binary", zero_division=0)
    r = dict(name=name, precision=round(pr, 3), recall=round(rc, 3), f1=round(f1, 3),
             pr_auc=round(average_precision_score(y, p), 3),
             recall_esc_cry=round(float((p[esc_cry] > 0.5).mean()), 3),
             recall_dac=round(float((p[dac] > 0.5).mean()), 3))
    esc = clips.source.values[cw] == "ESC-50"
    pr2, rc2, f12, _ = precision_recall_fscore_support(y[esc], p[esc] > 0.5, average="binary", zero_division=0)
    r["esc_only"] = dict(precision=round(pr2, 3), recall=round(rc2, 3), f1=round(f12, 3),
                         pr_auc=round(average_precision_score(y[esc], p[esc]), 3))
    r["events"] = {f"t{t}_k{k}of{n}": events(p, t, k, n)
                   for t in (0.3, 0.5, 0.7, 0.9) for (k, n) in ((1, 1), (2, 3), (3, 4))}
    res["models"][m] = r
    print(m, {k: v for k, v in r.items() if k != "events"}, r["events"]["t0.5_k3of4"]["missed_esc_pct"], r["events"]["t0.5_k1of1"]["fa_h"], r["events"]["t0.5_k3of4"]["fa_h"], flush=True)

# hard negatives vs other ESC-50 classes
hard = clips.category.isin(HARD_NEG).values
res["hard_neg_clips"] = int(hard.sum())

# ---------------- figures
FIG.mkdir(exist_ok=True)
fig, ax = plt.subplots(figsize=(5.8, 4.4))
for (m, name), st in zip(MODELS.items(), ["-", "--", "-.", "-", ":"]):
    pr, rc, _ = precision_recall_curve(y, P[m])
    ax.plot(rc, pr, st, lw=2, label=f"{name} (AP = {res['models'][m]['pr_auc']:.2f})")
ax.set_xlabel("Recall"); ax.set_ylabel("Precision"); ax.set_xlim(0, 1); ax.set_ylim(0, 1.02)
ax.grid(alpha=0.3); ax.legend(loc="lower left")
fig.tight_layout(); fig.savefig(FIG / "pr_curves.png", dpi=200); plt.close(fig)

best = max(["svm", "rf", "cnn", "yamnet_lr"], key=lambda m: res["models"][m]["esc_only"]["pr_auc"])
res["best"] = best
fig, axs = plt.subplots(1, 2, figsize=(7.0, 3.6), sharey=True)
ths = np.round(np.arange(0.1, 0.96, 0.05), 2)
for ax, m in zip(axs, ("rf", "yamnet_lr")):
    for (k, n), mk in zip(((1, 1), (2, 3), (3, 4)), "osD"):
        pts = [events(P[m], t, k, n) for t in ths]
        ax.plot([e["missed_esc_pct"] for e in pts], [e["fa_h"] for e in pts], marker=mk, ms=5, lw=2,
                label="every window" if n == 1 else f"{k} of the last {n} windows")
    ax.set_title(MODELS[m]); ax.set_xlabel("Missed ESC-50 cry episodes, %"); ax.set_xlim(-3, 100)
    ax.set_yscale("log"); ax.grid(True, which="both", alpha=0.3)
axs[0].set_ylabel("False alarms per hour (log scale)"); axs[1].legend(title="Decision rule")
fig.tight_layout(); fig.savefig(FIG / "fa_tradeoff.png", dpi=200); plt.close(fig)

cfg = "t0.5_k3of4"
cats = {}
for m in ("svm", "cnn", "yamnet_lr"):
    for c, v in res["models"][m]["events"]["t0.5_k1of1"]["fa_cat"].items():
        cats.setdefault(c, {})[m] = v
top = sorted(cats, key=lambda c: -sum(cats[c].values()))[:10]
fig, ax = plt.subplots(figsize=(6.3, 4.0))
x = np.arange(len(top)); wdt = 0.27
for i, m in enumerate(("svm", "cnn", "yamnet_lr")):
    ax.barh(x + (i - 1) * wdt, [cats[c].get(m, 0) for c in top], wdt, label=MODELS[m])
ax.set_yticks(x, [c.replace("_", " ") for c in top]); ax.invert_yaxis()
ax.set_xlabel("False alarm events (threshold 0.5, every window)"); ax.grid(axis="x", alpha=0.3); ax.legend()
fig.tight_layout(); fig.savefig(FIG / "fa_categories.png", dpi=200); plt.close(fig)
res["top_fa_categories"] = {c: cats[c] for c in top}
json.dump(res, open(OUT, "w"), indent=1)
print("best", best)
