"""Page-level evaluation on the MUSCIMA++ writer-independent test pages.

  * notehead localization: candidate recall (before SVM) and precision/recall/F1 of heads the
    SVM accepts as notes (one-to-one match: predicted centre inside a GT notehead box);
  * duration accuracy and dot accuracy on matched heads with an in-vocabulary GT duration;
  * pitch: staff-position accuracy on matched heads (clef-independent), using GT staff lines;
  * end-to-end: per staff, edit-distance error rate between the recognized token sequence and
    the GT sequence built from the annotation graph by the same monophonic sequencer:
    full (position+duration), position only, duration only, pitch names with GT clefs (GT side)
    vs predicted clefs (pipeline side);
  * processing time per page.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from sheet2sound import config as C, datasets as D, pipeline as P  # noqa: E402
from sheet2sound.classify import load_classifier  # noqa: E402
from sheet2sound.sequence import build_sequence, edit_distance, token_strings  # noqa: E402


def inside(pt, box, tol=3):
    return box[0] - tol <= pt[0] <= box[2] + tol and box[1] - tol <= pt[1] <= box[3] + tol


def gt_pos(staff, y):
    ly = staff["lines_y"]
    return (ly[4] - y) / ((ly[4] - ly[0]) / 8.0)


def gt_sequences(nodes, staves):
    gts = D.gt_symbols(nodes)
    seqs = {}
    for sid, st in staves.items():
        ev = []
        for g in gts:
            if g["staff"] != sid:
                continue
            x0, y0, x1, y1 = g["bbox"]
            e = {"kind": g["kind"], "label": g["label"], "x0": x0, "x1": x1, "pos": gt_pos(st, (y0 + y1) / 2)}
            if g["kind"] in ("note", "rest"):
                e["dotted"] = g["dotted"]
            if g["kind"] == "rest":
                e["rest_kind"] = g["rest_kind"]
            if g["kind"] == "note" and g["label"] is None:
                e["label"] = "out_of_vocab"
            ev.append(e)
        space = (st["lines_y"][4] - st["lines_y"][0]) / 4
        seqs[sid] = build_sequence(ev, space)
    return seqs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--classifier", default="classical", choices=["classical", "cnn", "cnn_context"])
    ap.add_argument("--out", default=None, help="results subfolder (default: muscima for classical, "
                                                "muscima_<classifier> otherwise)")
    a = ap.parse_args()
    clf, note = load_classifier(a.classifier)
    if note:
        raise SystemExit(note)  # never report a fallback run under the CNN's name
    _, test_pages = D.muscima_split()
    page_rows, head_rows, seq_rows = [], [], []
    for page in test_pages:
        nodes = D.load_muscima_page(page)
        gts = D.gt_symbols(nodes)
        gnotes = [g for g in gts if g["kind"] == "note"]
        gstaves = D.gt_staves(nodes)
        res = P.run(D.muscima_image(page), clf)
        staves = res.stage1["staves"]

        cand_hit = sum(any(inside(h["center"], g["bbox"]) for h in res.heads) for g in gnotes)
        accepted = [h for h in res.heads if h["pred"] in C.NOTE_CLASSES]
        used = set()
        tp = 0
        for h in accepted:
            best = None
            for i, g in enumerate(gnotes):
                if i not in used and inside(h["center"], g["bbox"]):
                    best = i
                    break
            if best is None:
                continue
            used.add(best)
            tp += 1
            g = gnotes[best]
            st_pred = staves[h["staff"]]
            gst = gstaves.get(g["staff"])
            row = {"page": page, "gt_label": g["label"], "pred_label": h["pred"], "gt_dotted": g["dotted"]}
            from sheet2sound.noteheads import find_dot
            row["pred_dotted"] = find_dot(res.stage1["symbols"], h["bbox"], res.stage1["staff_space"])
            if gst is not None:
                gx0, gy0, gx1, gy1 = g["bbox"]
                row["gt_pos"] = int(round(gt_pos(gst, (gy0 + gy1) / 2)))
                row["pred_pos"] = int(round(st_pred.position(*h["center"])))
                # staff assignment check: predicted staff must be the GT staff
                row["staff_ok"] = abs(st_pred.center_y - gst["lines_y"][2]) < 2 * st_pred.space
            head_rows.append(row)

        page_rows.append({"page": page, "gt_heads": len(gnotes), "candidates": len(res.heads),
                          "candidate_hits": cand_hit, "accepted": len(accepted), "tp": tp,
                          "gt_staves": len(gstaves), "det_staves": len(staves), **res.timings})

        # End-to-end sequences: match predicted staves to GT staves by centre.
        gseq = gt_sequences(nodes, gstaves)
        matched_pred = set()
        for sid, gst in sorted(gstaves.items(), key=lambda kv: kv[1]["lines_y"][2]):
            cy = gst["lines_y"][2]
            cand = [i for i, s in enumerate(staves) if abs(s.center_y - cy) < 2 * s.space and i not in matched_pred]
            ptoks = res.tokens[cand[0]] if cand else []
            if cand:
                matched_pred.add(cand[0])
            r = {"page": page, "staff": sid, "gt_len": len(gseq[sid]), "pred_len": len(ptoks), "matched": bool(cand)}
            for mode in ("full", "pitch", "duration", "name"):
                r["ed_" + mode] = edit_distance(token_strings(gseq[sid], mode), token_strings(ptoks, mode))
            seq_rows.append(r)
        for i, s in enumerate(staves):  # spurious staves: every token is an insertion
            if i not in matched_pred and res.tokens[i]:
                r = {"page": page, "staff": f"spurious{i}", "gt_len": 0, "pred_len": len(res.tokens[i]), "matched": False}
                for mode in ("full", "pitch", "duration", "name"):
                    r["ed_" + mode] = len(res.tokens[i])
                seq_rows.append(r)
        print(page, f"heads gt={len(gnotes)} tp={tp} acc={len(accepted)} t={res.timings['total']:.1f}s")

    pages, heads, seqs = pd.DataFrame(page_rows), pd.DataFrame(head_rows), pd.DataFrame(seq_rows)
    out = C.RESULTS / (a.out or ("muscima" if a.classifier == "classical" else f"muscima_{a.classifier}"))
    out.mkdir(parents=True, exist_ok=True)
    pages.to_csv(out / "pages.csv", index=False)
    heads.to_csv(out / "heads.csv", index=False)
    seqs.to_csv(out / "sequences.csv", index=False)

    P_ = pages.tp.sum() / max(1, pages.accepted.sum())
    R_ = pages.tp.sum() / max(1, pages.gt_heads.sum())
    inv = heads[heads.gt_label.notna()]
    pos = heads[heads.gt_pos.notna()] if "gt_pos" in heads else heads.iloc[:0]
    pos_ok = pos[pos.staff_ok == True]  # noqa: E712
    gl = seqs.gt_len.sum()
    summary = {
        "test_pages": len(pages), "gt_noteheads": int(pages.gt_heads.sum()),
        "candidate_recall": pages.candidate_hits.sum() / pages.gt_heads.sum(),
        "candidates_per_gt_head": pages.candidates.sum() / pages.gt_heads.sum(),
        "notehead_precision": P_, "notehead_recall": R_, "notehead_f1": 2 * P_ * R_ / max(1e-9, P_ + R_),
        "duration_accuracy_matched": float((inv.gt_label == inv.pred_label).mean()),
        "dot_accuracy_matched": float((heads.gt_dotted == heads.pred_dotted).mean()),
        "dot_recall": float(heads[heads.gt_dotted].pred_dotted.mean()) if heads.gt_dotted.any() else None,
        "staff_assignment_accuracy": float(pos.staff_ok.mean()) if len(pos) else None,
        "pitch_position_accuracy": float((pos_ok.gt_pos == pos_ok.pred_pos).mean()) if len(pos_ok) else None,
        "pitch_position_within1": float((abs(pos_ok.gt_pos - pos_ok.pred_pos) <= 1).mean()) if len(pos_ok) else None,
        "gt_tokens": int(gl),
        "e2e_error_rate_full": seqs.ed_full.sum() / gl,
        "e2e_error_rate_position": seqs.ed_pitch.sum() / gl,
        "e2e_error_rate_duration": seqs.ed_duration.sum() / gl,
        "e2e_error_rate_pitchname": seqs.ed_name.sum() / gl,
        "staff_count_exact_pages": float((pages.gt_staves == pages.det_staves).mean()),
        "mean_time_s": pages.total.mean(), "mean_time_stage1_s": pages.stage1.mean(),
        "mean_time_stage2_s": pages.stage2.mean(),
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=1, default=float))
    for k, v in summary.items():
        print(f"{k:32s} {v:.4f}" if isinstance(v, float) else f"{k:32s} {v}")


if __name__ == "__main__":
    main()
