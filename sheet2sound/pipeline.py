"""End-to-end Sheet2Sound pipeline: image -> staves -> symbols -> pitch/duration tokens -> audio."""
import time
from dataclasses import dataclass, field

import cv2
import numpy as np

from . import config as C
from .noteheads import component_candidates, find_dot, notehead_candidates
from .preprocess import preprocess
from .sequence import build_sequence
from .staff import detect_staves, remove_staff_lines


@dataclass
class Result:
    stage1: dict
    heads: list = field(default_factory=list)
    comps: list = field(default_factory=list)
    events: list = field(default_factory=list)       # per staff: list of event dicts
    tokens: list = field(default_factory=list)       # per staff: list of tokens
    timings: dict = field(default_factory=dict)

    @property
    def flat_tokens(self):
        return [t for staff in self.tokens for t in staff]


def stage1(img):
    t0 = time.perf_counter()
    p = preprocess(img)
    staves, dbg = detect_staves(p["binary"], p["line_thickness"], p["staff_space"])
    sym, mask = remove_staff_lines(p["binary"], staves, p["line_thickness"], dbg["runlen"])
    p.update(staves=staves, symbols=sym, staff_mask=mask, hough=dbg, time=time.perf_counter() - t0)
    return p


def candidates(s1):
    d = s1["staff_space"]
    heads = notehead_candidates(s1["symbols"], s1["staves"], d)
    comps, lab = component_candidates(s1["symbols"], s1["staves"], d)
    return heads, comps, lab


def run(img, clf, clef_override=None):
    t0 = time.perf_counter()
    s1 = stage1(img)
    t1 = time.perf_counter()
    sym, staves, d = s1["symbols"], s1["staves"], s1["staff_space"]
    heads, comps, lab = candidates(s1)

    # Each classifier builds the crops it was trained on (HOG: baseline crops; CNN: its own mode).
    yh = clf.predict_candidates(sym, d, [{"kind": "note", "bbox": h["bbox"]} for h in heads])
    for h, y in zip(heads, yh):
        h["pred"] = str(y)
    note_heads = [h for h in heads if h["pred"] in C.NOTE_CLASSES]

    # Components that carry an accepted notehead are notes, not rests/clefs.
    note_labels = {int(lab[int(h["center"][1]), int(h["center"][0])]) for h in note_heads}
    comps = [c for c in comps if c["label_id"] not in note_labels]
    yc = clf.predict_candidates(sym, d, [{"kind": "comp", "bbox": c["bbox"], "label_id": c["label_id"]}
                                         for c in comps], lab)
    for c, y in zip(comps, yc):
        c["pred"] = str(y)
    t2 = time.perf_counter()

    events = [[] for _ in staves]
    for h in note_heads:
        st = staves[h["staff"]]
        x0, y0, x1, y1 = h["bbox"]
        events[h["staff"]].append({"kind": "note", "label": h["pred"], "x0": x0, "x1": x1,
                                   "pos": st.position(*h["center"]), "dotted": find_dot(sym, h["bbox"], d)})
    for c in comps:
        if c["pred"] in C.REST_CLASSES or c["pred"] in C.CLEF_CLASSES:
            st = staves[c["staff"]]
            x0, y0, x1, y1 = c["bbox"]
            kind = "rest" if c["pred"].startswith("rest") else "clef"
            ev = {"kind": kind, "label": c["pred"], "x0": x0, "x1": x1, "pos": st.position(*c["center"])}
            if kind == "rest":
                ev["dotted"] = find_dot(sym, c["bbox"], d)
            events[c["staff"]].append(ev)

    tokens = [build_sequence(ev, st.space, clef_override=clef_override) for ev, st in zip(events, staves)]
    t3 = time.perf_counter()
    return Result(stage1=s1, heads=heads, comps=comps, events=events, tokens=tokens,
                  timings={"stage1": t1 - t0, "stage2": t2 - t1, "sequence": t3 - t2, "total": t3 - t0})


# ------------------------------------------------------------------ visualisation
COLORS = {"note_whole": (180, 60, 200), "note_half": (220, 120, 0), "note_quarter": (0, 160, 0),
          "note_eighth": (0, 120, 255), "note_sixteenth": (0, 0, 220)}


def draw_staves(s1):
    vis = cv2.cvtColor(255 - s1["binary"], cv2.COLOR_GRAY2BGR)
    for k, st in enumerate(s1["staves"]):
        xs = np.arange(st.x0, st.x1)
        for i in range(5):
            ys = np.round(st.line_y(i, xs)).astype(int)
            cv2.polylines(vis, [np.stack([xs, ys], 1).reshape(-1, 1, 2)], False, (0, 0, 255), 2)
        cv2.putText(vis, f"S{k + 1}", (max(0, st.x0 - 60), int(st.center_y) + 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2)
    return vis


def draw_hough(s1):
    vis = cv2.cvtColor(255 - s1["binary"], cv2.COLOR_GRAY2BGR) // 2 + 127
    for x1, y1, x2, y2 in s1["hough"]["segments"].astype(int):
        cv2.line(vis, (x1, y1), (x2, y2), (255, 0, 0), 2)
    return vis


def draw_candidates(res):
    vis = cv2.cvtColor(255 - res.stage1["symbols"], cv2.COLOR_GRAY2BGR)
    for h in res.heads:
        x0, y0, x1, y1 = h["bbox"]
        ok = h.get("pred") in C.NOTE_CLASSES
        cv2.rectangle(vis, (x0, y0), (x1, y1), (0, 170, 0) if ok else (160, 160, 160), 2)
    for c in res.comps:
        if c.get("pred") in C.REST_CLASSES + C.CLEF_CLASSES:
            x0, y0, x1, y1 = c["bbox"]
            cv2.rectangle(vis, (x0, y0), (x1, y1), (200, 0, 200), 2)
    return vis


def draw_recognition(res):
    vis = cv2.cvtColor(res.stage1["gray"], cv2.COLOR_GRAY2BGR)
    s = max(0.5, res.stage1["staff_space"] / 30)
    for staff_tokens, st in zip(res.tokens, res.stage1["staves"]):
        for t in staff_tokens:
            x = int(t["x0"])
            if t["type"] == "note":
                color = COLORS.get(t["label"], (0, 0, 0))
                y = int(st.line_y(4, x) - t["pos"] * st.space / 2)
                cv2.circle(vis, (int((t["x0"] + t["x1"]) / 2), y), int(st.space * 0.6), color, 2)
                txt = t["name"] + ("." if t["dotted"] else "")
                cv2.putText(vis, txt, (x, int(st.bottom + 2.2 * st.space)), cv2.FONT_HERSHEY_SIMPLEX,
                            0.6 * s, color, max(1, int(2 * s)))
            else:
                cv2.putText(vis, "R", (x, int(st.bottom + 2.2 * st.space)), cv2.FONT_HERSHEY_SIMPLEX,
                            0.6 * s, (200, 0, 200), max(1, int(2 * s)))
    for c in res.comps:
        if c.get("pred") in C.CLEF_CLASSES:
            x0, y0, x1, y1 = c["bbox"]
            cv2.rectangle(vis, (x0, y0), (x1, y1), (255, 0, 0), 2)
            cv2.putText(vis, c["pred"][5:].upper(), (x0, y0 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.8 * s, (255, 0, 0), 2)
    return vis
