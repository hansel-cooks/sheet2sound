"""Fig. 1: Sheet2Sound pipeline block diagram (three stages)."""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from sheet2sound import config as C  # noqa: E402

STAGES = [
    ("Stage 1: Pre-processing and staff detection", "#E8F0FB", [
        "Grayscale +\nadaptive threshold",
        "Hough de-skew +\nrun-length scale",
        "Hough line segments\n→ 5-line staves",
        "Line tracking +\nstaff-line removal"]),
    ("Stage 2: Localization and classification", "#EAF6EC", [
        "Notehead candidates\n(contours / blobs)",
        "HOG features\n(head + stem/flag)",
        "SVM: duration,\nrest, clef, other",
        "Pitch from staff\nposition + clef"]),
    ("Stage 3: MIDI and audio", "#FBF0E6", [
        "Monophonic\nsequencing",
        "MIDI compilation\n(pretty_midi)",
        "Audio rendering\n(FluidSynth)",
        "Upload-and-play\ninterface"]),
]


def main():
    fig, ax = plt.subplots(figsize=(10, 4.6))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 4.6)
    ax.axis("off")
    bw, bh, gap = 2.05, 0.62, 0.35
    centers = []
    for r, (title, color, boxes) in enumerate(STAGES):
        y = 3.75 - r * 1.45
        ax.add_patch(FancyBboxPatch((0.15, y - 0.55), 9.7, 1.25, boxstyle="round,pad=0.02,rounding_size=0.08",
                                    fc=color, ec="#9AA5B1", lw=0.8))
        ax.text(0.3, y + 0.52, title, fontsize=9.5, fontweight="bold", va="center", color="#24313F")
        row = []
        for i, txt in enumerate(boxes):
            x = 0.35 + i * (bw + gap)
            ax.add_patch(FancyBboxPatch((x, y - 0.42), bw, bh, boxstyle="round,pad=0.02,rounding_size=0.06",
                                        fc="white", ec="#4A5868", lw=0.9))
            ax.text(x + bw / 2, y - 0.11, txt, ha="center", va="center", fontsize=8.2, color="#1B2530")
            row.append((x, y - 0.11))
            if i:
                ax.add_patch(FancyArrowPatch((x - gap + 0.03, y - 0.11), (x - 0.03, y - 0.11),
                                             arrowstyle="-|>", mutation_scale=10, color="#4A5868", lw=1))
        centers.append(row)
    for r in range(2):  # last box of a stage -> first box of the next, routed through the gaps
        x0, y0 = centers[r][-1]
        x1, y1 = centers[r + 1][0]
        y_gap = (y0 + 0.11 - 0.55 + y1 + 0.11 + 0.70) / 2
        xs = [x0 + bw / 2, x0 + bw / 2, 0.24, 0.24]
        ys = [y0 - 0.31, y_gap, y_gap, y1]
        ax.plot(xs, ys, color="#4A5868", lw=1)
        ax.add_patch(FancyArrowPatch((0.24, y1), (x1 - 0.02, y1), arrowstyle="-|>", mutation_scale=10,
                                     color="#4A5868", lw=1))
    out = C.RESULTS / "figures"
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / "fig1_pipeline.png", dpi=220, bbox_inches="tight")
    print(out / "fig1_pipeline.png")


if __name__ == "__main__":
    main()
