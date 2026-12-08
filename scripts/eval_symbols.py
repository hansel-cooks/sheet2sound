"""Symbol classification on held-out writers, reported separately per dataset (report §VIII):
  * MUSCIMA++ annotated symbol recognition (crops at annotated symbols of test pages);
  * HOMUS isolated-symbol classification (writer-held-out HOMUS test split).
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from sheet2sound import config as C  # noqa: E402
from sheet2sound.classify import SymbolClassifier  # noqa: E402


def main():
    z = np.load(C.DATA / "features" / "symbols.npz")
    clf = SymbolClassifier()
    te = z["split"] == "test"
    is_homus = np.char.startswith(z["source"].astype(str), "homus")
    out = C.RESULTS / "classifier"
    out.mkdir(parents=True, exist_ok=True)
    summary = {}
    for name, m in [("MUSCIMA++", te & ~is_homus), ("HOMUS", te & is_homus)]:
        X, y = z["X"][m], z["y"][m]
        pred = clf.predict(X)
        ann = y != C.OTHER
        labels = [c for c in C.CLASSES if c in set(y)]
        rep = classification_report(y, pred, labels=labels, output_dict=True, zero_division=0)
        notes = np.isin(y, C.NOTE_CLASSES)
        summary[name] = {
            "n_test": int(len(y)), "n_annotated": int(ann.sum()),
            "accuracy_all": accuracy_score(y, pred),
            "accuracy_annotated_symbols": accuracy_score(y[ann], pred[ann]),
            "macro_f1": f1_score(y, pred, labels=labels, average="macro", zero_division=0),
            "note_duration_accuracy": accuracy_score(y[notes], pred[notes]),
            "per_class": {k: rep[k] for k in labels},
        }
        cm = confusion_matrix(y, pred, labels=labels)
        pd.DataFrame(cm, index=labels, columns=labels).to_csv(out / f"confusion_{name.replace('+', 'p')}.csv")
        print(f"{name}: n={len(y)}  acc(all)={summary[name]['accuracy_all']:.4f}  "
              f"acc(annotated)={summary[name]['accuracy_annotated_symbols']:.4f}  "
              f"macroF1={summary[name]['macro_f1']:.4f}  note-duration acc={summary[name]['note_duration_accuracy']:.4f}")
    (out / "test_metrics.json").write_text(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
