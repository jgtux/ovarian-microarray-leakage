"""How much of a 43-sample microarray result is the pipeline rather than the biology?

All five questions below are answered on the same file, and every number in
`README.md` comes from `outputs/results.json` produced by this script.

1. Probe selection *before* the split vs *inside* the fold, as a function of the
   number of probes k. The leak shows up on real labels and is glaring on random
   labels (nearest-centroid on 10 globally chosen probes reaches ~0.92 balanced
   accuracy on labels that are pure noise).
2. Re-hybridisation replay: `(dup)` arrays are replays of another sample, so a
   random split can put a sample and its replay on opposite sides. A group-aware
   split measures how much that is worth.
3. Nested CV: k chosen inside every outer fold, so the reported number has no
   selection step that saw the test sample.
4. Permutation test for the honest pipeline, so its accuracy carries a p-value
   rather than a story.
5. An unsupervised check on two samples the supervised task never sees
   (leukaemia lines): do they land away from ovarian tissue without labels?

Classifier: nearest centroid on standardised probes — what microarray papers of
the period actually used (Dudoit et al. 2002), and it needs no hyperparameters
beyond k, which keeps the comparison between protocols about the protocol.
"""
from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.feature_selection import f_classif
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
import data  # noqa: E402
import prep  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
N_BOOT = 2000
KS = (3, 10, 30, 100)


def select(X: np.ndarray, y: np.ndarray, k: int) -> np.ndarray:
    """Indices of the k probes with the largest one-way F statistic."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # constant probes -> nan F, handled below
        F, _ = f_classif(X, y)
    return np.argsort(-np.nan_to_num(F, nan=0.0))[:k]


def fit_score(Xtr: np.ndarray, ytr: np.ndarray, Xte: np.ndarray) -> np.ndarray:
    """Nearest centroid on standardised probes.

    Returns a decision score: distance to the class-1 centroid minus distance to
    the class-0 centroid, so score > 0 predicts class 1 and the score can be fed
    to AUC (the distance itself already has a meaningful sign and scale).
    """
    scaler = StandardScaler().fit(Xtr)
    Xtr, Xte = scaler.transform(Xtr), scaler.transform(Xte)
    cent = np.vstack([Xtr[ytr == c].mean(axis=0) for c in (0, 1)])
    d = np.stack([np.linalg.norm(Xte - c, axis=1) for c in cent])  # (2, n_te)
    return d[0] - d[1]


def leaky_predict(X, y, k: int) -> np.ndarray:
    """Select probes on ALL samples, then LOO-score with that probe set fixed."""
    Xs = X[:, select(X, y, k)]
    s = np.zeros(len(y))
    for i in range(len(y)):
        tr = np.flatnonzero(np.arange(len(y)) != i)
        s[i] = fit_score(Xs[tr], y[tr], Xs[[i]])[0]
    return s


def loo_predict(X, y, k: int, groups=None) -> np.ndarray:
    """Honest: selection, scaling and centroid fitting redone inside each fold.

    groups=None -> one sample per fold; otherwise each group is held out whole, so
    a sample and its `(dup)` replay never sit on opposite sides of a split.
    """
    keys = np.arange(len(y)) if groups is None else np.asarray(groups)
    s = np.zeros(len(y))
    for key in np.unique(keys):
        te = np.flatnonzero(keys == key)
        tr = np.flatnonzero(keys != key)
        if len(np.unique(y[tr])) < 2:  # degenerate fold: no class information
            s[te] = 0.0
            continue
        idx = select(X[tr], y[tr], k)
        s[te] = fit_score(X[tr][:, idx], y[tr], X[te][:, idx])
    return s


def nested_loo(X, y, ks=KS) -> tuple[np.ndarray, list[int]]:
    """Outer LOO; k chosen by 3-fold CV on the training part only."""
    s = np.zeros(len(y))
    chosen = []
    for i in range(len(y)):
        tr = np.flatnonzero(np.arange(len(y)) != i)
        best = (-1.0, ks[0])
        for k in ks:
            pred = np.zeros(len(tr))
            inner = StratifiedKFold(3, shuffle=True, random_state=0)
            for itr, ite in inner.split(X[tr], y[tr]):
                idx = select(X[tr][itr], y[tr][itr], k)
                pred[ite] = fit_score(X[tr][itr][:, idx], y[tr][itr], X[tr][ite][:, idx]) > 0
            acc = balanced_accuracy_score(y[tr], pred)
            if acc > best[0]:
                best = (acc, k)
        k = best[1]
        chosen.append(k)
        idx = select(X[tr], y[tr], k)
        s[i] = fit_score(X[tr][:, idx], y[tr], X[[i]][:, idx])[0]
    return s, chosen


def bootstrap_balanced(y, correct, seed: int = 0) -> list[float]:
    """Percentile CI for balanced accuracy, resampling within each class.

    A pooled bootstrap estimates the *accuracy* CI instead: with 38 vs 5 samples
    the majority class fills the resample and the interval says nothing about the
    class that actually decides balanced accuracy.
    """
    rng = np.random.default_rng(seed)
    idx = [np.flatnonzero(y == c) for c in np.unique(y)]
    boots = [
        np.mean([correct[v[rng.integers(0, len(v), len(v))]].mean() for v in idx])
        for _ in range(N_BOOT)
    ]
    return [round(float(q), 4) for q in np.percentile(boots, [2.5, 97.5])]


def score(y, s) -> dict:
    pred = (s > 0).astype(int)
    correct = pred == y
    out = {
        "balanced_acc": round(float(balanced_accuracy_score(y, pred)), 4),
        "balanced_acc_ci95": bootstrap_balanced(y, correct),
        "errors": f"{int((~correct).sum())}/{len(y)}",
    }
    if len(np.unique(y)) == 2:
        out["auc"] = round(float(roc_auc_score(y, s)), 4)
    return out


def unsupervised_check(X_raw: pd.DataFrame, meta: pd.DataFrame) -> dict:
    """PCA on all 49 samples; do the leukaemia lines land away from ovary?"""
    Z = prep.log2_clip(X_raw.to_numpy())
    Z = Z[:, prep.variance_filter(Z)]
    Z = StandardScaler().fit_transform(Z)
    pca = PCA(2, random_state=0).fit(Z)
    pcs = pca.transform(Z)
    cent = {c: pcs[meta["label"] == c].mean(axis=0) for c in ("normal", "ovarian_tumour")}
    leu = pcs[meta["label"] == "leukaemia"]
    d = {c: float(np.linalg.norm(leu - v, axis=1).mean()) for c, v in cent.items()}
    return {
        "explained_var_pc12": [round(float(v), 3) for v in pca.explained_variance_ratio_],
        "leukaemia_to_normal": round(d["normal"], 2),
        "leukaemia_to_tumour": round(d["ovarian_tumour"], 2),
        "leukaemia_nearer": min(d, key=d.get),
        "pca": {s: [round(float(a), 2), round(float(b), 2)] for s, (a, b) in zip(meta.index, pcs)},
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="leakage experiments on the ovarian microarray")
    ap.add_argument("--out", default=str(ROOT / "outputs"))
    ap.add_argument("--perms", type=int, default=200)
    ap.add_argument("--shuffles", type=int, default=10, help="label shuffles per k")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    X_raw, meta_all = data.load_raw()
    X, y, groups, meta = data.binary_task()
    Xl = prep.log2_clip(X.to_numpy())
    keep = prep.variance_filter(Xl)
    X = Xl[:, keep]
    print(f"task: {dict(meta['label'].value_counts())} -> {len(y)} samples, "
          f"{int(keep.sum())}/{keep.size} probes kept, {len(set(groups))} groups")

    rng = np.random.default_rng(0)
    prevalence = float((y == 1).mean())
    r: dict = {"dataset": {
        "n_samples": int(len(y)), "n_normal": int((y == 0).sum()), "n_tumour": int((y == 1).sum()),
        "n_probes": int(keep.sum()), "n_probes_raw": int(keep.size), "n_groups": int(len(set(groups))),
        # Why every number below is a balanced accuracy: always predicting "tumour"
        # already scores this much plain accuracy while learning nothing.
        "majority_class_accuracy": round(prevalence, 4),
        "n_leukaemia_unsupervised": int((meta_all["label"] == "leukaemia").sum()),
        "n_pool_unsupervised": int((meta_all["label"] == "pool").sum()),
    }}

    # --- 1. leak as a function of k, real and random labels -------------------
    real = {str(k): {"leaky": score(y, leaky_predict(X, y, k)),
                     "honest": score(y, loo_predict(X, y, k))} for k in KS}
    shuf = {}
    for k in KS:
        L, H = [], []
        for _ in range(args.shuffles):
            yp = rng.permutation(y)
            L.append(score(yp, leaky_predict(X, yp, k))["balanced_acc"])
            H.append(score(yp, loo_predict(X, yp, k))["balanced_acc"])
        shuf[str(k)] = {"leaky_mean": round(float(np.mean(L)), 4),
                        "leaky_max": round(float(np.max(L)), 4),
                        "honest_mean": round(float(np.mean(H)), 4),
                        "honest_max": round(float(np.max(H)), 4)}
    r["real_labels"] = real
    r["random_labels"] = shuf

    # --- 2. replay-aware split at the k with the largest apparent leak --------
    k = int(max(KS, key=lambda k: shuf[str(k)]["leaky_mean"] - shuf[str(k)]["honest_mean"]))
    r["grouped_split"] = {"k": k, "honest_grouped": score(y, loo_predict(X, y, k, groups=groups))}

    # --- 3. nested CV, no selection step outside the fold ---------------------
    s_nested, chosen = nested_loo(X, y)
    r["honest_nested"] = {**score(y, s_nested), "k_chosen_per_fold": chosen}

    # --- 4. noise probes + random labels: no signal anywhere ------------------
    Xn = np.hstack([X, prep.noise_probes(len(y), 2000)])
    yp = rng.permutation(y)
    r["noise_and_random_labels"] = {
        "n_noise_probes": 2000, "k": k,
        "leaky_balanced_acc": score(yp, leaky_predict(Xn, yp, k))["balanced_acc"],
        "honest_balanced_acc": score(yp, loo_predict(Xn, yp, k))["balanced_acc"],
    }

    # --- 5. permutation test for the honest pipeline --------------------------
    null = np.array([score(y, loo_predict(X, rng.permutation(y), k))["balanced_acc"]
                     for _ in range(args.perms)])
    obs = real[str(k)]["honest"]["balanced_acc"]
    r["permutation_test"] = {
        "k": k, "n_perms": args.perms, "observed": obs,
        "null_mean": round(float(null.mean()), 4),
        "null_p95": round(float(np.percentile(null, 95)), 4),
        "p_value": round(float((null >= obs).mean()), 4),
    }

    r["unsupervised_check"] = unsupervised_check(X_raw, meta_all)

    oof = pd.DataFrame({"sample": meta.index.to_numpy(), "label": meta["label"].to_numpy(),
                        "group": groups, "score_leaky": leaky_predict(X, y, k),
                        "score_honest": loo_predict(X, y, k)})
    oof.to_csv(out / "oof_predictions.csv", index=False)
    (out / "results.json").write_text(json.dumps(r, indent=2) + "\n")

    for kk in KS:
        print(f"k={kk:3d}  real: leaky {real[str(kk)]['leaky']['balanced_acc']:.3f} "
              f"honest {real[str(kk)]['honest']['balanced_acc']:.3f}   "
              f"random labels: leaky {shuf[str(kk)]['leaky_mean']:.3f} "
              f"honest {shuf[str(kk)]['honest_mean']:.3f}")
    print(f"nested: {r['honest_nested']['balanced_acc']}  perm p={r['permutation_test']['p_value']}"
          f"  (null mean {r['permutation_test']['null_mean']})")
    print(f"grouped(k={k}): {r['grouped_split']['honest_grouped']['balanced_acc']}")
    print("unsupervised:", {k2: v for k2, v in r["unsupervised_check"].items() if k2 != "pca"})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
