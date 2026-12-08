"""Staff-line detection evaluation on CVC-MUSCIMA (staff-removal set), held-out writers.

Ground truth: `gt/` holds exactly the staff-line pixels and `image/` = gt ∪ symbols (checked
in DEVLOG). Metrics per image, aggregated per distortion:
  * pixel level  : precision / recall / F1 of predicted staff-line pixels vs gt pixels;
  * line level   : a detected line is correct if >=50% of its sampled length lies on GT
                   staff-line pixels (within line thickness + 2 px);
  * staff level  : a detected staff is correct if all 5 of its lines are correct (a staff
                   shifted by one line fails, its fifth line falls in a space). The number of
                   GT staves is taken from the undistorted (ideal) version of the same page;
                   recall = correct staves / GT staves, precision = correct / detected;
  * processing time of Stage 1 (pre-processing + Hough staff detection + removal).
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from sheet2sound import config as C, datasets as D  # noqa: E402
from sheet2sound.preprocess import unwarp  # noqa: E402
from sheet2sound.pipeline import stage1  # noqa: E402
from sheet2sound.staff import staff_line_mask  # noqa: E402


def gt_lines(gt, d):
    """GT staff lines in the de-skewed frame. Gaps are bridged by a horizontal closing; pieces of
    one line that remain separate (long interruptions, typeset emulation) are merged when they
    lie at the same height and do not overlap horizontally. Returns a label image whose labels
    are line ids, the lines, and GT staves (lines grouped by staff-space spacing)."""
    k = max(15, 2 * d)
    # 5 px tall kernel also bridges gaps on sloped/curved lines; far below the line spacing.
    closed = cv2.morphologyEx(gt, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (k, 5)))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(closed, connectivity=8)
    t_gt = max(1, int(np.median(cv2.connectedComponentsWithStats(gt)[2][1:, cv2.CC_STAT_HEIGHT].clip(max=3 * d)))) if n > 1 else 1
    pieces = []
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        # a line piece is long and thin (area per column small), whatever its curvature
        if w < 2 * d or area / w > max(4 * t_gt, 0.6 * d):
            continue
        ys, xs = np.nonzero(lab[y:y + h, x:x + w] == i)
        pieces.append({"ids": [i], "cy": y + ys.mean(), "x0": x, "x1": x + w})
    pieces.sort(key=lambda p: p["cy"])
    lines = []
    for p in pieces:
        for l in lines:
            overlap = min(l["x1"], p["x1"]) - max(l["x0"], p["x0"])
            if abs(l["cy"] - p["cy"]) < 0.3 * d and overlap < 0.5 * d:
                l["ids"] += p["ids"]
                l["x0"], l["x1"] = min(l["x0"], p["x0"]), max(l["x1"], p["x1"])
                break
        else:
            lines.append(dict(p))
    lines = [l for l in lines if l["x1"] - l["x0"] >= 0.15 * gt.shape[1]]
    mapping = np.zeros(n, np.int32)
    for j, l in enumerate(lines, start=1):
        l["id"] = j
        mapping[l["ids"]] = j
    lab = mapping[lab]
    # Per-column y profile of every line (works for curved lines, where a mean y does not).
    W = gt.shape[1]
    cols = np.arange(0, W, 8)
    prof = np.full((len(lines) + 1, len(cols)), np.nan)
    sub = lab[:, cols]
    for j in range(1, len(lines) + 1):
        m = sub == j
        cnt = m.sum(0)
        ys = (m * np.arange(lab.shape[0])[:, None]).sum(0)
        prof[j, cnt > 0] = ys[cnt > 0] / cnt[cnt > 0]
    # Adjacent lines of one staff are ~1 space apart wherever both exist; union them.
    parent = list(range(len(lines) + 1))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for a in range(1, len(lines) + 1):
        for b in range(a + 1, len(lines) + 1):
            both = ~np.isnan(prof[a]) & ~np.isnan(prof[b])
            if both.sum() < 0.1 * len(cols):
                continue
            if np.median(np.abs(prof[a, both] - prof[b, both])) <= 1.4 * d:
                parent[find(a)] = find(b)
    groups = {}
    for j in range(1, len(lines) + 1):
        groups.setdefault(find(j), []).append(j)
    staves = [tuple(g) for g in groups.values() if len(g) == 5]
    return lab, lines, staves


def evaluate_one(dist, writer, page, img_path, gt_path):
    img = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
    gt = (cv2.imread(str(gt_path), cv2.IMREAD_GRAYSCALE) > 0).astype(np.uint8) * 255
    t0 = time.perf_counter()
    s1 = stage1(img)
    dt = time.perf_counter() - t0
    staves, t, d = s1["staves"], s1["line_thickness"], s1["staff_space"]

    # Map the predicted staff mask back to the original frame (de-skew, resizing).
    pred = unwarp(s1["staff_mask"].astype(np.uint8) * 255, s1["affine"], s1["input_shape"])
    if pred.shape != img.shape:
        pred = cv2.resize(pred, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)
    if abs(s1["skew_deg"]) > 0.2:
        # Rotating a thin-line mask back drops pixels; close the 1-px holes before scoring
        # (the result is intersected with the original ink below).
        pred = cv2.dilate(pred, np.ones((3, 3), np.uint8))
    ink = img > 0 if (img > 0).mean() < 0.5 else img == 0
    p, g = (pred > 0) & ink, gt > 0
    tp, fp, fn = int((p & g).sum()), int((p & ~g).sum()), int((~p & g).sum())

    # Line / staff level, in the de-skewed frame (GT warped the same way as the input).
    if gt.shape != tuple(s1["input_shape"]):
        gt = cv2.resize(gt, (s1["input_shape"][1], s1["input_shape"][0]), interpolation=cv2.INTER_NEAREST)
    gt_r = cv2.warpAffine(gt, s1["affine"], (s1["binary"].shape[1], s1["binary"].shape[0]),
                          flags=cv2.INTER_NEAREST, borderValue=0)
    # bridge dashes of interrupted lines so coverage measures the line, not the dash pattern
    gt_r = cv2.morphologyEx(gt_r, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (max(3, d), 1))) > 0
    h = gt_r.shape[0]
    correct_lines, correct_staves = 0, 0
    for st in staves:
        xs = np.arange(st.x0, st.x1, 8)
        ok_lines = 0
        for i in range(5):
            ys = np.round(st.line_y(i, xs)).astype(int)
            near = np.zeros(len(xs), bool)
            for off in range(-t - 2, t + 3):
                near |= gt_r[np.clip(ys + off, 0, h - 1), xs]
            ok_lines += near.mean() >= 0.5
        correct_lines += ok_lines
        correct_staves += ok_lines == 5
    # Number of GT staves = staves of the undistorted (ideal) version of the same page.
    ideal_gt = Path(str(gt_path).replace(f"{os.sep}{dist}{os.sep}", f"{os.sep}ideal{os.sep}"))
    g_ideal = (cv2.imread(str(ideal_gt), cv2.IMREAD_GRAYSCALE) > 0).astype(np.uint8) * 255
    _, glines, gt_staves = gt_lines(g_ideal, d)
    n_gt = len(gt_staves)
    return {"distortion": dist, "writer": writer, "page": page, "tp": tp, "fp": fp, "fn": fn,
            "det_lines": 5 * len(staves), "gt_lines": 5 * n_gt, "correct_lines": min(correct_lines, 5 * n_gt),
            "det_staves": len(staves), "gt_staves": n_gt, "gt_staves_found": min(correct_staves, n_gt),
            "det_staves_correct": correct_staves, "time_s": dt, "skew": s1["skew_deg"]}


def summarize(df):
    def agg(g):
        tp, fp, fn = g.tp.sum(), g.fp.sum(), g.fn.sum()
        p, r = tp / max(1, tp + fp), tp / max(1, tp + fn)
        return pd.Series({
            "images": len(g),
            "pixel_precision": p, "pixel_recall": r, "pixel_f1": 2 * p * r / max(1e-9, p + r),
            "line_precision": g.correct_lines.sum() / max(1, g.det_lines.sum()),
            "line_recall": g.correct_lines.sum() / max(1, g.gt_lines.sum()),
            "staff_precision": g.det_staves_correct.sum() / max(1, g.det_staves.sum()),
            "staff_recall": g.gt_staves_found.sum() / max(1, g.gt_staves.sum()),
            "mean_time_s": g.time_s.mean()})
    per = df.groupby("distortion")[df.columns.drop("distortion")].apply(agg)
    per.loc["ALL"] = agg(df)
    return per


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["test", "dev"], default="test")
    ap.add_argument("--jobs", type=int, default=6)
    ap.add_argument("--limit", type=int, default=0, help="pages per writer (0 = all)")
    a = ap.parse_args()
    tw = set(C.test_writers())
    writers = tw if a.split == "test" else set(range(1, 51)) - tw
    items = list(D.cvc_items(writers=writers))
    if a.limit:
        items = [it for it in items if int(it[2][1:]) <= a.limit]
    print(f"{len(items)} images, writers {sorted(writers)}")
    rows = Parallel(n_jobs=a.jobs, verbose=2)(delayed(evaluate_one)(*it) for it in items)
    df = pd.DataFrame(rows)
    out = C.RESULTS / "staff_cvc"
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / f"per_image_{a.split}.csv", index=False)
    s = summarize(df)
    s.to_csv(out / f"summary_{a.split}.csv")
    (out / f"summary_{a.split}.json").write_text(json.dumps(s.reset_index().to_dict("records"), indent=1))
    pd.set_option("display.width", 200)
    print(s.round(4))


if __name__ == "__main__":
    main()
