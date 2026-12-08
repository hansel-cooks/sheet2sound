"""Build the image-crop dataset for the CNN, together with HOG features of the SAME crops so the
SVM and the CNN are evaluated on identical samples.

Sample selection mirrors scripts/build_symbol_dataset.py (which built the published SVM's
features) with one fix: negatives were sampled with a seed from Python's hash(page), which is
randomized per process, so that set cannot be rebuilt exactly. Here the seed is
zlib.crc32(page). Annotated-symbol crops (notes at GT heads, rests, clefs) are deterministic in
both scripts; only the sampled 'other' negatives differ.

Splits (writer-disjoint, written to results/cnn/splits.json):
  * test : MUSCIMA++ official writer-independent writers; HOMUS 20 seeded test writers
           (identical to the published evaluation);
  * val  : 6 of the 43 MUSCIMA++ training writers and 10 of the 80 HOMUS training writers,
           drawn with a fixed seed; used only for early stopping / model selection;
  * train: the rest.
"""
import argparse
import json
import sys
import zlib
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from build_symbol_dataset import MAX_OTHER_PER_PAGE, inside, iou  # noqa: E402
from sheet2sound import config as C, datasets as D, pipeline as P  # noqa: E402
from sheet2sound.crops import CONTEXT_SHAPE, crop_shape, make_crop, raw_crop  # noqa: E402
from sheet2sound.features import homus_canonical, hog_features, to_canvas  # noqa: E402

OUT = C.DATA / "features" / "crops.npz"
N_VAL_MUSCIMA, N_VAL_HOMUS = 6, 10


def writer_splits():
    rng = np.random.default_rng(C.SEED + 1)
    train_pages, _ = D.muscima_split()
    mus_train_w = sorted({D.writer_of(p) for p in train_pages})
    mus_val = sorted(rng.choice(mus_train_w, N_VAL_MUSCIMA, replace=False).tolist())
    homus_all = sorted({int(p.name) for p in C.HOMUS_DIR.iterdir()})
    homus_test = sorted(D.homus_split(set(homus_all)))
    homus_train_w = [w for w in homus_all if w not in homus_test]
    homus_val = sorted(rng.choice(homus_train_w, N_VAL_HOMUS, replace=False).tolist())
    return {
        "muscima": {"test": C.test_writers(), "val": mus_val,
                    "train": [w for w in mus_train_w if w not in mus_val]},
        "homus": {"test": homus_test, "val": homus_val,
                  "train": [w for w in homus_train_w if w not in homus_val]},
    }


def item_record(kind, label, src, sym, bbox, d, lab=None, label_id=None):
    raw = raw_crop(kind, sym, bbox, d, lab, label_id)
    return (to_canvas(raw), make_crop("context", kind, sym, bbox, d, lab, label_id),
            hog_features(raw), label, src, kind)


def page_items(page):
    """Same candidate generation and labelling as build_symbol_dataset.page_samples."""
    rng = np.random.default_rng(zlib.crc32(page.encode()))
    s1 = P.stage1(D.muscima_image(page))
    sym, d = s1["symbols"], s1["staff_space"]
    heads, comps, lab = P.candidates(s1)
    gts = D.gt_symbols(D.load_muscima_page(page))
    notes = [g for g in gts if g["kind"] == "note"]
    others_gt = [g for g in gts if g["kind"] in ("rest", "clef")]
    recs = []
    for g in notes:
        if g["label"] is not None:
            recs.append(item_record("note", g["label"], "gt_note", sym, g["bbox"], d))
    neg_heads = [h for h in heads if not any(inside(h["center"], g["bbox"]) for g in notes)
                 and not any(inside(h["center"], g["bbox"], 0) for g in others_gt)]
    for i in rng.permutation(len(neg_heads))[:MAX_OTHER_PER_PAGE]:
        recs.append(item_record("note", C.OTHER, "neg_head", sym, neg_heads[i]["bbox"], d))
    matched, neg_comps = set(), []
    for c in comps:
        best = max(others_gt, key=lambda g: iou(c["bbox"], g["bbox"]), default=None)
        if best is not None and iou(c["bbox"], best["bbox"]) >= 0.5:
            matched.add(best["id"])
            recs.append(item_record("comp", best["label"], "cand_" + best["kind"], sym, c["bbox"], d,
                                    lab, c["label_id"]))
        elif not any(inside(g["bbox"][:2], c["bbox"], 2) and inside(g["bbox"][2:], c["bbox"], 2)
                     or iou(c["bbox"], g["bbox"]) > 0.2 for g in gts):
            neg_comps.append(c)
    for g in others_gt:
        if g["id"] not in matched:
            crop = raw_crop("region", sym, g["bbox"], d)
            if crop.size > 4 and crop.any():
                recs.append(item_record("region", g["label"], "gt_" + g["kind"], sym, g["bbox"], d))
    for i in rng.permutation(len(neg_comps))[:MAX_OTHER_PER_PAGE]:
        c = neg_comps[i]
        recs.append(item_record("comp", C.OTHER, "neg_comp", sym, c["bbox"], d, lab, c["label_id"]))
    return page, recs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=6)
    a = ap.parse_args()
    splits = writer_splits()
    wsplit = {("M", w): s for s, ws in splits["muscima"].items() for w in ws}
    wsplit.update({("H", w): s for s, ws in splits["homus"].items() for w in ws})

    cols = {k: [] for k in ["base", "ctx", "hog", "y", "group", "split", "source", "page", "kind",
                            "dataset", "has_ctx"]}

    def add(rec, ds, writer, page):
        base, ctx, hog, y, src, kind = rec
        cols["base"].append(base)
        cols["ctx"].append(ctx)
        cols["hog"].append(hog)
        cols["y"].append(y)
        cols["group"].append(f"{ds}{writer:03d}")
        cols["split"].append(wsplit[(ds, writer)])
        cols["source"].append(src)
        cols["page"].append(page)
        cols["kind"].append(kind)
        cols["dataset"].append("MUSCIMA++" if ds == "M" else "HOMUS")
        cols["has_ctx"].append(ds == "M")

    pages = D.muscima_pages()
    for page, recs in Parallel(n_jobs=a.jobs, verbose=2)(delayed(page_items)(p) for p in pages):
        for r in recs:
            add(r, "M", D.writer_of(page), page)

    empty_ctx = np.zeros(CONTEXT_SHAPE, np.uint8)
    for w, raw_label, mapped, strokes in D.load_homus():
        if mapped is None or not strokes:
            continue
        raw = homus_canonical(D.render_homus(strokes), mapped.startswith("note_"))
        add((to_canvas(raw), empty_ctx, hog_features(raw), mapped, "homus:" + raw_label, "homus"),
            "H", w, f"homus_w{w}")

    arrays = {k: np.stack(v) if k in ("base", "ctx", "hog") else np.array(v) for k, v in cols.items()}
    assert arrays["base"].shape[1:] == crop_shape("baseline")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT, **arrays)

    out = C.RESULTS / "cnn"
    out.mkdir(parents=True, exist_ok=True)
    counts = {}
    for ds in ("MUSCIMA++", "HOMUS"):
        for s in ("train", "val", "test"):
            m = (arrays["dataset"] == ds) & (arrays["split"] == s)
            lab, n = np.unique(arrays["y"][m], return_counts=True)
            counts[f"{ds}/{s}"] = {"n": int(m.sum()), "writers": int(len(set(arrays["group"][m]))),
                                   "classes": dict(zip(lab.tolist(), n.tolist()))}
            print(ds, s, int(m.sum()), dict(zip(lab.tolist(), n.tolist())))
    # writer-disjointness check across splits
    for ds in ("MUSCIMA++", "HOMUS"):
        g = {s: set(arrays["group"][(arrays["dataset"] == ds) & (arrays["split"] == s)]) for s in ("train", "val", "test")}
        assert not (g["train"] & g["val"]) and not (g["train"] & g["test"]) and not (g["val"] & g["test"]), ds
    (out / "splits.json").write_text(json.dumps({
        "writers": splits, "counts": counts,
        "crop_modes": {"baseline": "tight ink bbox -> pad 1:2 -> 32x64 (as HOG/SVM)",
                       "context": "3d x 9d window, all ink, fixed scale -> 32x96 (MUSCIMA++ only)"},
        "other_per_page_cap": MAX_OTHER_PER_PAGE, "negative_seed": "zlib.crc32(page)",
        "unsupported_labels": "32nd/64th notes and rests, grace notes (noteheadFullSmall) excluded; "
                              "HOMUS 32nd/64th classes excluded; HOMUS has no context crop"},
        indent=1))


if __name__ == "__main__":
    main()
