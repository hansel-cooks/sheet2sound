"""Loaders for MUSCIMA++ v2 (notation graph), HOMUS (online strokes) and CVC-MUSCIMA (staff removal)."""
import re
from dataclasses import dataclass, field

import cv2
import numpy as np

from . import config as C


# ---------------------------------------------------------------- MUSCIMA++ v2
@dataclass
class Node:
    id: int
    cls: str
    top: int
    left: int
    height: int
    width: int
    mask_rle: str
    outlinks: list = field(default_factory=list)
    inlinks: list = field(default_factory=list)

    @property
    def bbox(self):  # x0, y0, x1, y1 (exclusive)
        return self.left, self.top, self.left + self.width, self.top + self.height

    @property
    def center(self):
        return self.left + self.width / 2.0, self.top + self.height / 2.0

    def mask(self):
        vals = []
        for tok in self.mask_rle.split():
            v, n = tok.split(":")
            vals.append(np.full(int(n), int(v), np.uint8))
        m = np.concatenate(vals) if vals else np.zeros(0, np.uint8)
        return m[: self.height * self.width].reshape(self.height, self.width)


_NODE = re.compile(r"<Node>(.*?)</Node>", re.S)


def _tag(block, name, default=None):
    m = re.search(rf"<{name}>(.*?)</{name}>", block, re.S)
    return m.group(1).strip() if m else default


def load_muscima_page(name):
    text = (C.MUSCIMA_ANN / f"{name}.xml").read_text(encoding="utf-8")
    nodes = {}
    for b in _NODE.findall(text):
        n = Node(id=int(_tag(b, "Id")), cls=_tag(b, "ClassName"), top=int(_tag(b, "Top")),
                 left=int(_tag(b, "Left")), height=int(_tag(b, "Height")), width=int(_tag(b, "Width")),
                 mask_rle=_tag(b, "Mask", ""),
                 outlinks=[int(v) for v in _tag(b, "Outlinks", "").split()],
                 inlinks=[int(v) for v in _tag(b, "Inlinks", "").split()])
        nodes[n.id] = n
    return nodes


def muscima_pages():
    return sorted(p.stem for p in C.MUSCIMA_ANN.glob("CVC-MUSCIMA_*.xml"))


def writer_of(page):
    return int(page.split("_W-")[1][:2])


def muscima_split():
    test_w = set(C.test_writers())
    pages = muscima_pages()
    test = [p for p in pages if writer_of(p) in test_w]
    train = [p for p in pages if writer_of(p) not in test_w]
    assert set(C.muscima_test_pages()) <= set(test)
    return train, test


def muscima_image(page):
    return cv2.imread(str(C.MUSCIMA_IMG / f"{page}.png"), cv2.IMREAD_GRAYSCALE)


FLAG_COUNT = {"flag8thUp": 1, "flag8thDown": 1, "flag16thUp": 2, "flag16thDown": 2,
              "flag32ndUp": 3, "flag32ndDown": 3, "flag64thUp": 4, "flag64thDown": 4}
REST_MAP = {"restWhole": "rest_wholehalf", "restHalf": "rest_wholehalf", "restQuarter": "rest_quarter",
            "rest8th": "rest_eighth", "rest16th": "rest_sixteenth"}
REST_KIND = {"restWhole": "rest_whole", "restHalf": "rest_half", "restQuarter": "rest_quarter",
             "rest8th": "rest_eighth", "rest16th": "rest_sixteenth"}
CLEF_MAP = {"gClef": "clef_g", "fClef": "clef_f", "cClef": "clef_c"}
NOTEHEADS = ("noteheadFull", "noteheadHalf", "noteheadWhole")


def notehead_duration(n, nodes):
    """Duration class of a notehead from its graph neighbours, or None for classes outside the
    agreed vocabulary (32nd and shorter, grace notes)."""
    if n.cls == "noteheadWhole":
        return "note_whole"
    if n.cls == "noteheadHalf":
        return "note_half"
    outs = [nodes[i] for i in n.outlinks if i in nodes]
    k = sum(1 for o in outs if o.cls == "beam") + sum(FLAG_COUNT.get(o.cls, 0) for o in outs)
    return {0: "note_quarter", 1: "note_eighth", 2: "note_sixteenth"}.get(k)


def has_dot(n, nodes):
    return any(nodes[i].cls == "augmentationDot" for i in n.outlinks if i in nodes)


def staff_of(n, nodes):
    for i in n.outlinks:
        if i in nodes and nodes[i].cls == "staff":
            return i
    return None


def gt_symbols(nodes):
    """All ground-truth objects used by the evaluation, as plain dicts."""
    out = []
    for n in nodes.values():
        rec = {"id": n.id, "bbox": n.bbox, "staff": staff_of(n, nodes), "node_cls": n.cls}
        if n.cls in NOTEHEADS:
            rec.update(kind="note", label=notehead_duration(n, nodes), dotted=has_dot(n, nodes))
        elif n.cls in REST_MAP:
            rec.update(kind="rest", label=REST_MAP[n.cls], rest_kind=REST_KIND[n.cls], dotted=has_dot(n, nodes))
        elif n.cls in CLEF_MAP:
            rec.update(kind="clef", label=CLEF_MAP[n.cls])
        else:
            continue
        out.append(rec)
    return out


def gt_staves(nodes):
    """Staff id -> 5 staff-line y-centres (top first) and x-extent, from staffLine annotations."""
    out = {}
    for n in nodes.values():
        if n.cls != "staff":
            continue
        lines = sorted((nodes[i] for i in n.outlinks if i in nodes and nodes[i].cls == "staffLine"),
                       key=lambda l: l.top)
        if len(lines) != 5:
            continue
        ys = []
        for l in lines:
            m = l.mask()
            rows = np.arange(l.height)[:, None]
            cnt = m.sum(0)
            ys.append(l.top + float((m * rows).sum() / max(1, cnt.sum())))
        out[n.id] = {"lines_y": np.array(ys), "x0": n.left, "x1": n.left + n.width, "top": n.top,
                     "bottom": n.top + n.height}
    return out


# ---------------------------------------------------------------- HOMUS
HOMUS_MAP = {"Whole-Note": "note_whole", "Half-Note": "note_half", "Quarter-Note": "note_quarter",
             "Eighth-Note": "note_eighth", "Sixteenth-Note": "note_sixteenth",
             "Whole-Half-Rest": "rest_wholehalf", "Quarter-Rest": "rest_quarter",
             "Eighth-Rest": "rest_eighth", "Sixteenth-Rest": "rest_sixteenth",
             "G-Clef": "clef_g", "F-Clef": "clef_f", "C-Clef": "clef_c"}
# Symbols outside the vocabulary that a page detector can meet in a staff -> negative class.
# 32nd/64th notes and rests are excluded entirely (not "other": they are real notes/rests).
HOMUS_OTHER = {"Sharp", "Flat", "Natural", "Double-Sharp", "Barline", "Dot", "Common-Time", "Cut-Time",
               "2-2-Time", "2-4-Time", "3-4-Time", "3-8-Time", "4-4-Time", "6-8-Time", "9-8-Time", "12-8-Time"}


def load_homus():
    """List of (writer, homus_label, mapped_label, strokes) for every sample."""
    out = []
    for wdir in sorted(C.HOMUS_DIR.iterdir(), key=lambda p: int(p.name)):
        for f in sorted(wdir.glob("*.txt")):
            lines = f.read_text().strip().splitlines()
            label = lines[0].strip()
            strokes = []
            for l in lines[1:]:
                pts = [tuple(map(int, p.split(","))) for p in l.strip().strip(";").split(";") if p]
                if pts:
                    strokes.append(np.array(pts, np.int32))
            mapped = HOMUS_MAP.get(label, C.OTHER if label in HOMUS_OTHER else None)
            out.append((int(wdir.name), label, mapped, strokes))
    return out


def homus_split(writers, test_frac=0.2):
    rng = np.random.default_rng(C.SEED)
    ws = np.array(sorted(writers))
    test = set(rng.choice(ws, size=int(round(test_frac * len(ws))), replace=False).tolist())
    return test


def render_homus(strokes, margin=4):
    """Render online strokes to a binary ink image (ink=255). Pen width scales with symbol size
    so the stroke/size ratio is close to that of MUSCIMA handwriting."""
    pts = np.concatenate(strokes)
    x0, y0 = pts.min(0)
    x1, y1 = pts.max(0)
    size = max(x1 - x0, y1 - y0, 1)
    thick = max(2, int(round(0.03 * size)) + 1)
    pad = margin + thick
    img = np.zeros((y1 - y0 + 2 * pad + 1, x1 - x0 + 2 * pad + 1), np.uint8)
    for s in strokes:
        s = s - [x0 - pad, y0 - pad]
        if len(s) == 1:
            cv2.circle(img, tuple(int(v) for v in s[0]), thick, 255, -1)
        else:
            cv2.polylines(img, [s.reshape(-1, 1, 2)], False, 255, thick, cv2.LINE_AA)
    return np.where(img > 127, 255, 0).astype(np.uint8)


# ---------------------------------------------------------------- CVC-MUSCIMA staff removal
def cvc_root():
    return C.CVC_SR_DIR / "CvcMuscima-Distortions"


def cvc_items(distortions=None, writers=None):
    """Yield (distortion, writer, page, image_path, gt_path). In this release `image` is the
    full page and `gt` contains only the staff-line pixels (verified in scripts/check_cvc.py)."""
    root = cvc_root()
    for ddir in sorted(p for p in root.iterdir() if p.is_dir()):
        if distortions and ddir.name not in distortions:
            continue
        for wdir in sorted(ddir.glob("w-*")):
            w = int(wdir.name[2:])
            if writers is not None and w not in writers:
                continue
            for img in sorted((wdir / "image").glob("*.png")):
                yield ddir.name, w, img.stem, img, wdir / "gt" / img.name
