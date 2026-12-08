"""Pitch mapping and monophonic sequencing.

The same functions turn ground-truth symbols (evaluation) and recognized symbols (pipeline)
into token sequences, so the end-to-end comparison is like-for-like.
"""
import numpy as np

from . import config as C

SEMITONES = [0, 2, 4, 5, 7, 9, 11]


def step_to_midi(step):
    octave, letter = divmod(int(step), 7)
    return 12 * (octave + 1) + SEMITONES[letter]


def step_to_name(step):
    octave, letter = divmod(int(step), 7)
    return f"{C.LETTERS[letter]}{octave}"


def clef_bottom_step(clef, anchor_pos=None):
    """Diatonic step of the bottom staff line. A C clef marks C4 on the line through its centre
    (alto = middle line, tenor = fourth line), so it is anchored at the detected position."""
    if clef == "clef_c" and anchor_pos is not None:
        line_pos = 2 * int(round(anchor_pos / 2.0))
        return C.step_of("C4") - line_pos
    return C.CLEF_BOTTOM_STEP.get(clef, C.CLEF_BOTTOM_STEP["clef_g"])


def rest_kind(label, pos):
    """Whole and half rests share a shape: a whole rest hangs below a line, a half rest sits on
    one. pos = vertical centre in half-spaces above the bottom line."""
    if label != "rest_wholehalf":
        return label
    line = 2 * round(pos / 2.0)
    return "rest_whole" if pos < line else "rest_half"


def build_sequence(events, space, default_clef="clef_g", clef_override=None):
    """events: dicts with kind in {note, rest, clef}, x0, x1, y_top, pos (half-spaces),
    label (duration/rest/clef class), dotted.

    Reading is monophonic: events are sorted by x; notes overlapping in x (chords, second
    voices) collapse to the top note, and rests that overlap a note are dropped.
    Returns tokens: dicts {type: note|rest, step, midi, name, beats, dotted, x0, x1}.
    """
    clef = default_clef
    clef_anchor = None
    evs = sorted(events, key=lambda e: (e["x0"] + e["x1"]) / 2.0)
    notes = [e for e in evs if e["kind"] == "note"]
    groups = []
    for e in notes:
        cx = (e["x0"] + e["x1"]) / 2.0
        if groups and abs(cx - groups[-1]["cx"]) < 0.6 * space:
            groups[-1]["members"].append(e)
        else:
            groups.append({"cx": cx, "members": [e]})
    note_spans = [(min(m["x0"] for m in g["members"]), max(m["x1"] for m in g["members"])) for g in groups]

    merged = []
    for g in groups:
        top = max(g["members"], key=lambda m: m["pos"])  # highest pitch = top note
        merged.append(dict(top, _x=g["cx"]))
    for e in evs:
        if e["kind"] == "rest":
            cx = (e["x0"] + e["x1"]) / 2.0
            if any(a - 0.2 * space <= cx <= b + 0.2 * space for a, b in note_spans):
                continue
            merged.append(dict(e, _x=cx))
        elif e["kind"] == "clef":
            merged.append(dict(e, _x=(e["x0"] + e["x1"]) / 2.0))
    merged.sort(key=lambda e: e["_x"])

    tokens = []
    for e in merged:
        if e["kind"] == "clef":
            if clef_override is None:
                clef, clef_anchor = e["label"], e.get("pos")
            continue
        if e["kind"] == "note":
            label = e["label"]
            if label not in C.BEATS:
                continue
            base = clef_bottom_step(clef_override or clef, clef_anchor if not clef_override else None)
            p = int(round(e["pos"]))
            step = base + p
            beats = C.BEATS[label] * (1.5 if e.get("dotted") else 1.0)
            tokens.append({"type": "note", "pos": p, "step": step, "midi": step_to_midi(step),
                           "name": step_to_name(step), "label": label, "beats": beats,
                           "dotted": bool(e.get("dotted")), "x0": e["x0"], "x1": e["x1"]})
        else:
            kind = e.get("rest_kind") or rest_kind(e["label"], e["pos"])
            if kind not in C.BEATS:
                continue
            beats = C.BEATS[kind] * (1.5 if e.get("dotted") else 1.0)
            tokens.append({"type": "rest", "label": kind, "beats": beats, "dotted": bool(e.get("dotted")),
                           "x0": e["x0"], "x1": e["x1"]})
    return tokens


def token_strings(tokens, mode="full"):
    """String form for edit distance. mode: full (pitch+duration), pitch (staff position only),
    duration (duration only)."""
    out = []
    for t in tokens:
        if t["type"] == "note":
            dur = f"{t['label']}{'.' if t['dotted'] else ''}"
            out.append({"full": f"N{t['pos']}:{dur}", "pitch": f"N{t['pos']}", "duration": f"N:{dur}",
                        "name": f"N{t['name']}"}[mode])
        else:
            dur = f"{t['label']}{'.' if t['dotted'] else ''}"
            out.append({"full": f"R:{dur}", "pitch": "R", "duration": f"R:{dur}", "name": "R"}[mode])
    return out


def edit_distance(a, b):
    n, m = len(a), len(b)
    dp = np.arange(m + 1)
    for i in range(1, n + 1):
        prev, dp[0] = dp[0], i
        for j in range(1, m + 1):
            cur = dp[j]
            dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prev + (a[i - 1] != b[j - 1]))
            prev = cur
    return int(dp[m])
