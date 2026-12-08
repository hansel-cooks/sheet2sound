"""Train the HOG + RBF-SVM symbol classifier on MUSCIMA++ train + HOMUS train (SPEC.md).

Hyperparameters (C, gamma) are chosen by writer-grouped 3-fold CV on a stratified subsample;
the final model is fit on the full training set (with the 'other' class capped). Test splits
of both datasets are never touched here.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.model_selection import GridSearchCV, GroupKFold

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from sheet2sound import config as C  # noqa: E402
from sheet2sound.classify import SymbolClassifier, make_svm  # noqa: E402

OTHER_CAP = 12000
CV_SUBSAMPLE = 15000


def main():
    z = np.load(C.DATA / "features" / "symbols.npz")
    tr = z["split"] == "train"
    X, y, g = z["X"][tr], z["y"][tr], z["group"][tr]
    rng = np.random.default_rng(C.SEED)

    idx_other = np.where(y == C.OTHER)[0]
    keep = np.concatenate([np.where(y != C.OTHER)[0],
                           rng.choice(idx_other, size=min(OTHER_CAP, len(idx_other)), replace=False)])
    X, y, g = X[keep], y[keep], g[keep]
    print("training samples", len(y), dict(zip(*np.unique(y, return_counts=True))))

    # Stratified subsample for the grid search (rare classes kept whole).
    sub = []
    for c in np.unique(y):
        ii = np.where(y == c)[0]
        n = min(len(ii), max(400, int(CV_SUBSAMPLE * len(ii) / len(y))))
        sub.append(rng.choice(ii, size=n, replace=False))
    sub = np.concatenate(sub)
    grid = GridSearchCV(make_svm(), {"svc__C": [1, 10, 30], "svc__gamma": ["scale", 5e-4, 2e-3]},
                        cv=GroupKFold(n_splits=3), scoring="f1_macro", n_jobs=6, verbose=1)
    t0 = time.time()
    grid.fit(X[sub], y[sub], groups=g[sub])
    print("grid search %.0fs" % (time.time() - t0), grid.best_params_, "cv macro-F1 %.4f" % grid.best_score_)

    t0 = time.time()
    model = make_svm(grid.best_params_["svc__C"], grid.best_params_["svc__gamma"])
    model.fit(X, y)
    print("final fit %.0fs" % (time.time() - t0))
    SymbolClassifier(model).save()
    out = C.RESULTS / "classifier"
    out.mkdir(parents=True, exist_ok=True)
    cv = {k: (v.tolist() if hasattr(v, "tolist") else v) for k, v in grid.cv_results_.items()
          if k.startswith(("param", "mean_test", "std_test", "rank"))}
    (out / "training.json").write_text(json.dumps({
        "best_params": grid.best_params_, "cv_macro_f1": grid.best_score_, "n_train": int(len(y)),
        "n_cv_subsample": int(len(sub)), "other_cap": OTHER_CAP, "cv_results": cv}, indent=1, default=str))


if __name__ == "__main__":
    main()
