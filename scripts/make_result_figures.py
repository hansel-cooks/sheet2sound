"""Result figures for the report (static, print/light mode).

Fig. 2: pipeline stages on a crop of a MUSCIMA++ *test* page (shown only, never tuned on).
Fig. 3: staff detection on CVC-MUSCIMA test writers per distortion (two small multiples).
Fig. 4: row-normalized confusion matrix, MUSCIMA++ test symbols.
Fig. 5: quarter/eighth/sixteenth confusion, HOG+SVM vs the two CNNs, on identical MUSCIMA++ test crops.
"""
import json
import sys
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from sheet2sound import config as C, datasets as D, pipeline as P  # noqa: E402
from sheet2sound.classify import SymbolClassifier  # noqa: E402

OUT = C.RESULTS / "figures"
SERIES_1 = "#2a78d6"
INK, INK2, GRID = "#0b0b0b", "#52514e", "#dcdbd6"
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"],
                     "font.size": 8, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.titlesize": 8.5})


def fig2_stages(page="CVC-MUSCIMA_W-31_N-07_D-ideal"):
    res = P.run(D.muscima_image(page), SymbolClassifier())
    s1 = res.stage1
    st = s1["staves"][0]
    y0, y1 = int(st.top - 4 * st.space), int(st.bottom + 3.5 * st.space)
    x0, x1 = int(st.x0), int(st.x0 + 0.45 * (st.x1 - st.x0))
    panels = [("(a) input", cv2.cvtColor(s1["gray"], cv2.COLOR_GRAY2RGB)),
              ("(b) Hough segments", cv2.cvtColor(P.draw_hough(s1), cv2.COLOR_BGR2RGB)),
              ("(c) tracked staff lines", cv2.cvtColor(P.draw_staves(s1), cv2.COLOR_BGR2RGB)),
              ("(d) staff removed; notehead candidates (green accepted, grey rejected)",
               cv2.cvtColor(P.draw_candidates(res), cv2.COLOR_BGR2RGB)),
              ("(e) recognized pitch and duration", cv2.cvtColor(P.draw_recognition(res), cv2.COLOR_BGR2RGB))]
    fig, axes = plt.subplots(len(panels), 1, figsize=(7.0, 1.25 * len(panels)))
    for ax, (title, img) in zip(axes, panels):
        ax.imshow(img[max(0, y0):y1, x0:x1])
        ax.set_title(title, loc="left", color=INK, pad=2)
        ax.axis("off")
    fig.tight_layout(h_pad=0.4)
    fig.savefig(OUT / "fig2_stages.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def fig3_staff():
    s = pd.read_csv(C.RESULTS / "staff_cvc" / "summary_test.csv", index_col=0)
    s = s.drop(index="ALL")
    s = s.sort_values("staff_recall")
    names = [n.replace("staffline-", "line ").replace("-variation", " var.").replace("-", " ") for n in s.index]
    fig, axes = plt.subplots(2, 1, figsize=(3.5, 4.6), sharex=True)
    for ax, col, title in [(axes[0], "staff_recall", "Staff recall (all 5 lines correct)"),
                           (axes[1], "pixel_f1", "Staff-line pixel F1")]:
        ax.barh(np.arange(len(s)), s[col].values, height=0.62, color=SERIES_1)
        ax.set_xlim(0, 1)
        ax.set_title(title, loc="left", color=INK)
        ax.grid(axis="x", color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    for ax in axes:
        ax.set_yticks(np.arange(len(s)))
        ax.set_yticklabels(names, fontsize=7)
    fig.tight_layout()
    fig.savefig(OUT / "fig3_staff_cvc.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def fig4_confusion():
    cm = pd.read_csv(C.RESULTS / "classifier" / "confusion_MUSCIMApp.csv", index_col=0)
    norm = cm.div(cm.sum(1).replace(0, 1), axis=0)
    labels = [l.replace("note_", "N ").replace("rest_", "R ").replace("clef_", "clef ").replace("wholehalf", "whole/half")
              for l in cm.index]
    fig, ax = plt.subplots(figsize=(3.4, 3.2))
    ax.imshow(norm.values, cmap="Blues", vmin=0, vmax=1)
    for i in range(len(cm)):
        for j in range(len(cm)):
            v = norm.values[i, j]
            if v >= 0.01:
                ax.text(j, i, f"{100 * v:.0f}", ha="center", va="center", fontsize=5,
                        color="white" if v > 0.55 else INK)
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=90, fontsize=6)
    ax.set_yticklabels(labels, fontsize=6)
    ax.set_xlabel("predicted")
    ax.set_ylabel("ground truth")
    fig.tight_layout()
    fig.savefig(OUT / "fig4_confusion_muscima.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def fig5_qes_cnn():
    crops = json.loads((C.RESULTS / "cnn" / "compare_crops.json").read_text())["datasets"]["MUSCIMA++"]
    names = [("svm", "HOG + SVM"), ("cnn", "CNN, baseline crop"), ("cnn_context", "CNN, context crop")]
    labels = ["quarter", "eighth", "16th"]
    fig, axes = plt.subplots(1, 3, figsize=(3.5, 1.45))
    for ax, (k, title) in zip(axes, names):
        cm = np.array(crops[k]["all_test_writers"]["qes_confusion"], float)
        norm = cm / np.maximum(cm.sum(1, keepdims=True), 1)
        ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
        for i in range(3):
            for j in range(3):
                ax.text(j, i, f"{100 * norm[i, j]:.0f}", ha="center", va="center", fontsize=6,
                        color="white" if norm[i, j] > 0.55 else INK)
        ax.set_title(title, fontsize=6.5)
        ax.set_xticks(range(3))
        ax.set_xticklabels(labels, fontsize=5.5)
        ax.set_yticks(range(3))
        ax.set_yticklabels(labels if k == "svm" else [], fontsize=5.5)
    axes[0].set_ylabel("ground truth", fontsize=6)
    axes[1].set_xlabel("predicted", fontsize=6)
    fig.tight_layout(pad=0.3, w_pad=0.4)
    fig.savefig(OUT / "fig5_qes_cnn.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    which = sys.argv[1:] or ["2", "3", "4", "5"]
    if "3" in which:
        fig3_staff()
    if "4" in which:
        fig4_confusion()
    if "5" in which:
        fig5_qes_cnn()
    if "2" in which:
        fig2_stages()
    print(sorted(p.name for p in OUT.iterdir()))
