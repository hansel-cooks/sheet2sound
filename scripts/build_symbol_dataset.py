"""Build HOG feature sets for the symbol classifier from MUSCIMA++ pages and HOMUS.

MUSCIMA++ crops are produced by the same Stage-1/2 code used at inference (our own staff
removal and candidate generators), then labelled by matching to the annotation graph:
  * notes  : crops at every ground-truth notehead (duration from stem/beam/flag links);
  * rests/clefs: inference components matched to GT (IoU >= 0.5), plus GT boxes for misses;
  * other  : candidates that match no annotated note/rest/clef (hard negatives).
HOMUS samples are rendered from strokes. Every sample carries a writer group and split.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from sheet2sound import config as C, datasets as D, pipeline as P  # noqa: E402
from sheet2sound.features import component_crop, hog_features, homus_canonical, note_crop  # noqa: E402

MAX_OTHER_PER_PAGE = 120


def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / ua if ua > 0 else 0.0


def inside(pt, box, tol=3):
    return box[0] - tol <= pt[0] <= box[2] + tol and box[1] - tol <= pt[1] <= box[3] + tol


def page_samples(page, split):
    rng = np.random.default_rng(abs(hash(page)) % (2 ** 32))
    s1 = P.stage1(D.muscima_image(page))
    sym, d = s1["symbols"], s1["staff_space"]
    heads, comps, lab = P.candidates(s1)
    gts = D.gt_symbols(D.load_muscima_page(page))
    notes = [g for g in gts if g["kind"] == "note"]
    others_gt = [g for g in gts if g["kind"] in ("rest", "clef")]
    X, y, src = [], [], []

    for g in notes:
        if g["label"] is None:
            continue
        X.append(hog_features(note_crop(sym, g["bbox"], d)))
        y.append(g["label"])
        src.append("gt_note")

    neg_heads = [h for h in heads if not any(inside(h["center"], g["bbox"]) for g in notes)
                 and not any(inside(h["center"], g["bbox"], 0) for g in others_gt)]
    for h in rng.permutation(len(neg_heads))[:MAX_OTHER_PER_PAGE]:
        X.append(hog_features(note_crop(sym, neg_heads[h]["bbox"], d)))
        y.append(C.OTHER)
        src.append("neg_head")

    matched = set()
    neg_comps = []
    for c in comps:
        best = max(others_gt, key=lambda g: iou(c["bbox"], g["bbox"]), default=None)
        if best is not None and iou(c["bbox"], best["bbox"]) >= 0.5:
            matched.add(best["id"])
            X.append(hog_features(component_crop(None, c["bbox"], lab, c["label_id"])))
            y.append(best["label"])
            src.append("cand_" + best["kind"])
        elif not any(inside(g["bbox"][:2], c["bbox"], 2) and inside(g["bbox"][2:], c["bbox"], 2)
                     or iou(c["bbox"], g["bbox"]) > 0.2 for g in gts):
            neg_comps.append(c)
    for g in others_gt:
        if g["id"] not in matched:
            crop = component_crop(sym, g["bbox"])
            if crop.size > 4 and crop.any():
                X.append(hog_features(crop))
                y.append(g["label"])
                src.append("gt_" + g["kind"])
    for i in rng.permutation(len(neg_comps))[:MAX_OTHER_PER_PAGE]:
        c = neg_comps[i]
        X.append(hog_features(component_crop(None, c["bbox"], lab, c["label_id"])))
        y.append(C.OTHER)
        src.append("neg_comp")

    n = len(y)
    return (np.array(X, np.float32), np.array(y), np.array([f"M{D.writer_of(page):02d}"] * n),
            np.array([split] * n), np.array(src), np.array([page] * n))


def homus_samples():
    data = D.load_homus()
    test_w = D.homus_split({w for w, *_ in data})
    X, y, g, sp, src, pg = [], [], [], [], [], []
    for w, raw, mapped, strokes in data:
        if mapped is None or not strokes:
            continue
        img = D.render_homus(strokes)
        crop = homus_canonical(img, mapped.startswith("note_"))
        X.append(hog_features(crop))
        y.append(mapped)
        g.append(f"H{w:03d}")
        sp.append("test" if w in test_w else "train")
        src.append("homus:" + raw)
        pg.append(f"homus_w{w}")
    return (np.array(X, np.float32), np.array(y), np.array(g), np.array(sp), np.array(src), np.array(pg))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--out", default=str(C.DATA / "features" / "symbols.npz"))
    a = ap.parse_args()
    train, test = D.muscima_split()
    jobs = [(p, "train") for p in train] + [(p, "test") for p in test]
    parts = Parallel(n_jobs=a.jobs, verbose=5)(delayed(page_samples)(p, s) for p, s in jobs)
    parts.append(homus_samples())
    cols = [np.concatenate([p[i] for p in parts]) for i in range(6)]
    names = ["X", "y", "group", "split", "source", "page"]
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, **dict(zip(names, cols)))
    y, split, src = cols[1], cols[3], cols[4]
    dataset = np.where(np.char.startswith(src.astype(str), "homus"), "HOMUS", "MUSCIMA++")
    for ds in ("MUSCIMA++", "HOMUS"):
        for s in ("train", "test"):
            m = (dataset == ds) & (split == s)
            labels, counts = np.unique(y[m], return_counts=True)
            print(ds, s, int(m.sum()), dict(zip(labels.tolist(), counts.tolist())))


if __name__ == "__main__":
    main()
