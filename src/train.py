"""Out-of-fold training of all models with grouped 5-fold cross-validation.

For every outer fold the test windows are never used for training or for
choosing hyperparameters (inner grouped CV on the training folds only).
Output: cache/oof_<model>.npy with one probability per window.
"""
import sys, json, time
import numpy as np
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold, GridSearchCV
from common import CACHE, all_windows
from features import build

SEED = 42
clips, _, clip_of_win = all_windows(audio=False)
y = clips.label.values[clip_of_win]
fold = clips.fold.values[clip_of_win]
groups = clips.group.values[clip_of_win]


def inner_search(est, grid, X, yy, g, max_n=6000):
    rng = np.random.default_rng(SEED)
    idx = rng.choice(len(X), min(max_n, len(X)), replace=False)
    gs = GridSearchCV(est, grid, scoring="average_precision", cv=GroupKFold(3), n_jobs=2)
    gs.fit(X[idx], yy[idx], groups=g[idx])
    return gs.best_params_


def sk_model(name):
    if name == "svm":
        est = make_pipeline(StandardScaler(), SVC(kernel="rbf", class_weight="balanced", probability=True, random_state=SEED))
        grid = {"svc__C": [1, 10], "svc__gamma": ["scale", 0.01]}
    elif name == "rf":
        est = RandomForestClassifier(n_estimators=300, class_weight="balanced", n_jobs=2, random_state=SEED)
        grid = {"max_depth": [None, 20], "min_samples_leaf": [1, 3]}
    elif name == "yamnet_lr":
        est = make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=3000))
        grid = {"logisticregression__C": [0.01, 0.1, 1]}
    return est, grid


def cnn(input_shape, mu, sd):
    import tensorflow as tf
    L = tf.keras.layers
    m = tf.keras.Sequential([L.Input(input_shape), L.Rescaling(1.0 / sd, offset=-mu / sd)])
    for f in (16, 32, 64):
        m.add(L.Conv2D(f, 3, padding="same", use_bias=False))
        m.add(L.BatchNormalization()); m.add(L.ReLU()); m.add(L.MaxPooling2D(2))
    m.add(L.GlobalAveragePooling2D()); m.add(L.Dense(64, activation="relu"))
    m.add(L.Dropout(0.3)); m.add(L.Dense(1, activation="sigmoid"))
    m.compile(tf.keras.optimizers.Adam(1e-3), "binary_crossentropy", metrics=[tf.keras.metrics.AUC(curve="PR", name="prauc")])
    return m


def run(name):
    feat = {"svm": "mfcc", "rf": "mfcc", "yamnet_lr": "yamnet", "cnn": "logmel"}[name]
    X = build(feat)
    oof = np.zeros(len(y), np.float32)
    info = []
    for k in range(5):
        tr, te = fold != k, fold == k
        t = time.time()
        if name == "cnn":
            import tensorflow as tf
            tf.keras.utils.set_random_seed(SEED + k)
            mu, sd = float(X[tr].mean()), float(X[tr].std())   # statistics of the training folds only
            Xn = X[..., None]                                   # view, no copy; scaling is done inside the model
            # validation split by groups, taken from the training folds only
            tr_idx = np.where(tr)[0]
            ug = np.unique(groups[tr_idx]); rng = np.random.default_rng(SEED + k)
            val_g = set(rng.choice(ug, len(ug) // 10, replace=False))
            vmask = np.array([g in val_g for g in groups[tr_idx]])
            a, v = tr_idx[~vmask], tr_idx[vmask]
            pos = y[a].mean(); cw = {0: 0.5 / (1 - pos), 1: 0.5 / pos}
            m = cnn(Xn.shape[1:], mu, sd)
            es = tf.keras.callbacks.EarlyStopping("val_prauc", mode="max", patience=5, restore_best_weights=True)
            h = m.fit(Xn[a], y[a], validation_data=(Xn[v], y[v]), epochs=40, batch_size=64,
                      class_weight=cw, callbacks=[es], verbose=0)
            oof[te] = m.predict(Xn[te], batch_size=256, verbose=0).ravel()
            best = {"epochs": int(np.argmax(h.history["val_prauc"]) + 1)}
            if k == 0:
                m.save(CACHE / "cnn_fold0.keras"); json.dump({"mu": float(mu), "sd": float(sd)}, open(CACHE / "cnn_norm.json", "w"))
        else:
            est, grid = sk_model(name)
            best = inner_search(est, grid, X[tr], y[tr], groups[tr])
            est.set_params(**best).fit(X[tr], y[tr])
            oof[te] = est.predict_proba(X[te])[:, 1]
            if k == 0:
                import joblib; joblib.dump(est, CACHE / f"{name}_fold0.joblib")
        info.append({"fold": k, "best": best, "seconds": round(time.time() - t, 1)})
        print(name, info[-1], flush=True)
    np.save(CACHE / f"oof_{name}.npy", oof)
    json.dump(info, open(CACHE / f"train_{name}.json", "w"), indent=1)


if __name__ == "__main__":
    for n in sys.argv[1:]:
        run(n)
