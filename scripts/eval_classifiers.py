"""Crop-level comparison of the published HOG+SVM and the CNNs on identical held-out crops.

Every model is scored on the same test samples of data/features/crops.npz: the SVM on the HOG
vector of each crop, the baseline CNN on the same crop's 32x64 canvas, the context CNN on the
context crop (MUSCIMA++ only). MUSCIMA++ and HOMUS are reported separately.

Also reported:
  * reproduction check of the published SVM numbers on the rebuilt annotated crops;
  * MUSCIMA++ results without test writer W-12 (one W-12 page was viewed during development);
  * exact McNemar tests (paired, annotated MUSCIMA++ crops) SVM vs each CNN;
  * CPU time per crop for each classifier's full predict_candidates path (crop building +
    features + prediction) on the candidates of three MUSCIMA++ test pages, same machine, same
    process, no other load; the CNN also with a single thread.
"""
import json
import os
import platform
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import binomtest
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from sheet2sound import config as C, datasets as D, pipeline as P  # noqa: E402
from sheet2sound.classify import CNN_PATHS, SymbolClassifier  # noqa: E402
from sheet2sound.cnn import CNNClassifier  # noqa: E402

OUT = C.RESULTS / "cnn"
QES = ["note_quarter", "note_eighth", "note_sixteenth"]
PUBLISHED = json.loads((C.RESULTS / "classifier" / "test_metrics.json").read_text())


def metrics(y, pred):
    labels = [c for c in C.CLASSES if c in set(y)]
    ann = y != C.OTHER
    notes = np.isin(y, C.NOTE_CLASSES)
    p, r, f, s = precision_recall_fscore_support(y, pred, labels=labels, zero_division=0)
    qes = np.isin(y, QES)
    return {
        "n": int(len(y)), "n_annotated": int(ann.sum()),
        "accuracy_all": accuracy_score(y, pred),
        "accuracy_annotated": accuracy_score(y[ann], pred[ann]),
        "macro_f1": f1_score(y, pred, labels=labels, average="macro", zero_division=0),
        "note_duration_accuracy": accuracy_score(y[notes], pred[notes]),
        "quarter_eighth_sixteenth_accuracy": accuracy_score(y[qes], pred[qes]) if qes.any() else None,
        "per_class": {c: {"precision": float(p[i]), "recall": float(r[i]), "f1": float(f[i]), "support": int(s[i])}
                      for i, c in enumerate(labels)},
        "qes_confusion": confusion_matrix(y[qes], pred[qes], labels=QES).tolist() if qes.any() else None,
    }, labels


def mcnemar(y, a, b):
    ca, cb = a == y, b == y
    n01, n10 = int((ca & ~cb).sum()), int((~ca & cb).sum())
    p = binomtest(n01, n01 + n10, 0.5).pvalue if n01 + n10 else 1.0
    return {"svm_right_cnn_wrong": n01, "svm_wrong_cnn_right": n10, "p_value_exact": float(p)}


def timing(models, pages):
    items = []
    for page in pages:
        s1 = P.stage1(D.muscima_image(page))
        heads, comps, lab = P.candidates(s1)
        items.append((s1["symbols"], s1["staff_space"], [{"kind": "note", "bbox": h["bbox"]} for h in heads],
                      [{"kind": "comp", "bbox": c["bbox"], "label_id": c["label_id"]} for c in comps], lab))
    n = sum(len(h) + len(c) for _, _, h, c, _ in items)
    res = {}
    for name, (clf, threads) in models.items():
        torch.set_num_threads(threads)
        clf.predict_candidates(items[0][0], items[0][1], items[0][2][:8])  # warm-up
        t0 = time.perf_counter()
        for sym, d, h, c, lab in items:
            clf.predict_candidates(sym, d, h)
            clf.predict_candidates(sym, d, c, lab)
        dt = time.perf_counter() - t0
        res[name] = {"crops": n, "seconds": dt, "ms_per_crop": 1000 * dt / n, "s_per_page": dt / len(items),
                     "torch_threads": threads}
    return res


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    z = np.load(C.DATA / "features" / "crops.npz")
    te = z["split"] == "test"
    svm = SymbolClassifier()
    cnns = {k: CNNClassifier(p) for k, p in CNN_PATHS.items() if p.exists()}
    rep = {"hardware": {"cpu": platform.processor(), "logical_cpus": os.cpu_count(), "torch_default_threads": torch.get_num_threads(),
                        "python": platform.python_version(), "torch": torch.__version__},
           "models": {k: {"checkpoint": str(p.relative_to(C.ROOT)), **cnns[k].meta} for k, p in CNN_PATHS.items() if k in cnns},
           "datasets": {}}
    rows = []
    for ds in ("MUSCIMA++", "HOMUS"):
        m = te & (z["dataset"] == ds)
        y = z["y"][m]
        preds = {"svm": svm.predict(z["hog"][m])}
        if "cnn" in cnns:
            preds["cnn"] = cnns["cnn"].predict_images(z["base"][m])
        if "cnn_context" in cnns and ds == "MUSCIMA++":
            preds["cnn_context"] = cnns["cnn_context"].predict_images(z["ctx"][m])
        groups = z["group"][m]
        rep["datasets"][ds] = {}
        for name, pr in preds.items():
            met, labels = metrics(y, pr)
            entry = {"all_test_writers": met}
            if ds == "MUSCIMA++":
                k = groups != "M012"
                entry["without_W12"], _ = metrics(y[k], pr[k])
                ann = y != C.OTHER
                if name != "svm":
                    entry["mcnemar_vs_svm_annotated"] = mcnemar(y[ann], preds["svm"][ann], pr[ann])
            rep["datasets"][ds][name] = entry
            pd.DataFrame(confusion_matrix(y, pr, labels=labels), index=labels, columns=labels).to_csv(
                OUT / f"confusion_{ds.replace('+', 'p')}_{name}.csv")
            rows.append([ds, name, met["n"], met["accuracy_all"], met["accuracy_annotated"], met["macro_f1"],
                         met["note_duration_accuracy"], met["quarter_eighth_sixteenth_accuracy"]])
        pub = PUBLISHED[ds]
        svm_now = rep["datasets"][ds]["svm"]["all_test_writers"]
        rep["datasets"][ds]["svm_reproduction"] = {
            "published_accuracy_annotated": pub["accuracy_annotated_symbols"], "rebuilt_accuracy_annotated": svm_now["accuracy_annotated"],
            "published_n_annotated": pub["n_annotated"], "rebuilt_n_annotated": svm_now["n_annotated"],
            "published_accuracy_all": pub["accuracy_all"], "rebuilt_accuracy_all": svm_now["accuracy_all"],
            "note": "annotated crops are deterministic; 'other' negatives were re-sampled (see build_crop_dataset.py)"}

    test_pages = [p for p in D.muscima_split()[1]][:3]
    tm = {"svm": (svm, torch.get_num_threads())}
    for k, c in cnns.items():
        tm[k] = (c, torch.get_num_threads())
        tm[k + "_1thread"] = (c, 1)
    rep["timing"] = {"pages": test_pages, "method": "predict_candidates on all note+component candidates "
                     "of the pages (crop building + features + prediction), after one warm-up call",
                     "results": timing(tm, test_pages)}
    (OUT / "compare_crops.json").write_text(json.dumps(rep, indent=1, default=float))
    df = pd.DataFrame(rows, columns=["dataset", "model", "n", "acc_all", "acc_annotated", "macro_f1",
                                     "note_duration_acc", "q/e/s_acc"])
    df.to_csv(OUT / "compare_crops_summary.csv", index=False)
    pd.set_option("display.width", 200)
    print(df.round(4).to_string(index=False))
    for ds in ("MUSCIMA++", "HOMUS"):
        print(ds, "SVM reproduction:", {k: (round(v, 4) if isinstance(v, float) else v)
                                         for k, v in rep["datasets"][ds]["svm_reproduction"].items() if k != "note"})
    for k, v in rep["timing"]["results"].items():
        print(f"timing {k:20s} {v['ms_per_crop']:.2f} ms/crop  {v['s_per_page']:.2f} s/page ({v['torch_threads']} threads)")


if __name__ == "__main__":
    main()
