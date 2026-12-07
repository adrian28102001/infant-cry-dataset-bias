"""Prevalence-controlled comparison of the existing out-of-fold predictions (no retraining).

PR-AUC (average precision) depends on the share of positives: 25.5 % in the pooled data, 2 % in the
ESC-50 subset (360 cry + 17,640 negative windows). To separate the effect of the source from that of
prevalence, 360 Donate-a-cry cry windows are drawn at random and scored against the same 17,640 ESC-50
negatives (2 % prevalence), 200 times. ROC-AUC, which does not depend on prevalence, is also reported.
Also: snoring clips per official ESC-50 fold, and the variance explained by the two PCA components.
usage: python prevalence.py <out_json>   (run after train.py and evaluate.py)"""
import sys, json
import numpy as np
from sklearn.metrics import average_precision_score as ap, roc_auc_score as auc
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from common import CACHE, all_windows

clips, _, cid = all_windows(audio=False)
y = clips.label.values[cid]; src = clips.source.values[cid]
esc = src == "ESC-50"; dac = src == "donateacry"; neg = esc & (y == 0)
assert (esc & (y == 1)).sum() == 360 and neg.sum() == 17640 and dac.sum() == 5691
P = {m: np.load(CACHE / f"oof_{m}.npy") for m in ("svm", "rf", "cnn", "yamnet_lr")}
P["yamnet_zero"] = np.load(CACHE / "feat_yamnet_scores.npy")[:, 20]   # "Baby cry, infant cry"
rng = np.random.default_rng(0)
dac_i, neg_i = np.where(dac)[0], np.where(neg)[0]
res = {"models": {}}
for m, p in P.items():
    draws = []
    for _ in range(200):
        s = np.concatenate([rng.choice(dac_i, 360, replace=False), neg_i])
        draws.append(ap(y[s], p[s]))
    res["models"][m] = dict(pr_auc_pooled=round(ap(y, p), 3), pr_auc_esc_subset=round(ap(y[esc], p[esc]), 3),
                            pr_auc_dac_at_2pct=round(float(np.mean(draws)), 3),
                            pr_auc_dac_at_2pct_p2_5_p97_5=[round(float(np.percentile(draws, q)), 3) for q in (2.5, 97.5)],
                            roc_auc_esc_subset=round(auc(y[esc], p[esc]), 3),
                            roc_auc_dac_vs_esc_negatives=round(auc(y[dac | neg], p[dac | neg]), 3))
    print(m, res["models"][m], flush=True)
res["snoring_clips_per_fold"] = {int(k): int(v) for k, v in
                                 clips[clips.category == "snoring"].fold.value_counts().sort_index().items()}
res["pca_explained_variance"] = {}
for name in ("mfcc", "yamnet"):
    Z = StandardScaler().fit_transform(np.asarray(np.load(CACHE / f"feat_{name}.npy", mmap_mode="r")))
    res["pca_explained_variance"][name] = [round(float(v), 3) for v in PCA(2, random_state=0).fit(Z).explained_variance_ratio_]
print(res["snoring_clips_per_fold"], res["pca_explained_variance"])
json.dump(res, open(sys.argv[1], "w"), indent=1)
