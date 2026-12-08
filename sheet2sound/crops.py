"""Single source of truth for symbol crops, used identically by dataset building and inference.

Candidate kinds:
  * "note"   - a notehead box; the crop covers its stem and flags/beams;
  * "comp"   - a connected component given by a label image (rest/clef/other candidates);
  * "region" - a ground-truth box cut from the staff-removed image (training only, for
               annotated rests/clefs that no inference component matched).

Crop modes:
  * "baseline" - the HOG/SVM crop: ink connected to the head (or the component's ink), tight
                 bounding box, head flipped to the bottom, padded to 1:2 and resized to 32x64.
                 Absolute scale is lost (every crop fills the canvas).
  * "context"  - fixed scale in staff spaces: ALL ink inside a 3d x 9d window centred on the
                 head (or component), head flipped to the bottom, resized to 32x96
                 (~10.7 px per staff space). Neighbouring stems and the full beam stay visible,
                 and beam thickness/count is comparable across symbols. Needs the staff space d,
                 so it is not defined for HOMUS (no staff).
"""
import cv2
import numpy as np

from .features import component_crop, note_crop, to_canvas

BASELINE_SHAPE = (64, 32)           # (H, W) == features.CANVAS_H, CANVAS_W
CONTEXT_SHAPE = (96, 32)
CONTEXT_WIN = (3.0, 9.0)            # window width, height in staff spaces


def raw_crop(kind, sym, bbox, d, lab=None, label_id=None):
    """Variable-size crop that the HOG features are computed from (unchanged baseline code)."""
    if kind == "note":
        return note_crop(sym, bbox, d)
    if kind == "comp":
        return component_crop(None, bbox, lab, label_id)
    if kind == "region":
        return component_crop(sym, bbox)
    raise ValueError(kind)


def stem_down(sym, head_bbox, d):
    """Same orientation rule as note_crop: the head lies in the upper half of its connected ink."""
    hx0, hy0, hx1, hy1 = head_bbox
    cy = (hy0 + hy1) / 2.0
    H, W = sym.shape
    wx0, wx1 = int(max(0, hx0 - 0.6 * d)), int(min(W, hx1 + 1.3 * d))
    wy0, wy1 = int(max(0, cy - 4.2 * d)), int(min(H, cy + 4.2 * d))
    win = sym[wy0:wy1, wx0:wx1]
    n, lab = cv2.connectedComponents(win, connectivity=8)
    hb = lab[max(0, hy0 - wy0):hy1 - wy0, max(0, hx0 - wx0):hx1 - wx0]
    ids = np.unique(hb[hb > 0])
    ink = np.isin(lab, ids) if len(ids) else np.zeros_like(win, bool)
    ink[max(0, hy0 - wy0):hy1 - wy0, max(0, hx0 - wx0):hx1 - wx0] |= hb >= 0
    ink &= win > 0
    ys = np.nonzero(ink)[0]
    if len(ys) == 0:
        return False
    return (cy - wy0) < (ys.min() + ys.max() + 1) / 2.0


def _window(sym, cx, cy, w, h):
    """Fixed-size window centred on (cx, cy), zero-padded outside the image."""
    H, W = sym.shape
    x0, y0 = int(round(cx - w / 2)), int(round(cy - h / 2))
    x1, y1 = x0 + int(round(w)), y0 + int(round(h))
    out = np.zeros((y1 - y0, x1 - x0), np.uint8)
    sx0, sy0, sx1, sy1 = max(0, x0), max(0, y0), min(W, x1), min(H, y1)
    if sx1 > sx0 and sy1 > sy0:
        out[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = sym[sy0:sy1, sx0:sx1]
    return out


def context_crop(kind, sym, bbox, d, lab=None, label_id=None):
    x0, y0, x1, y1 = bbox
    cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
    win = _window(sym, cx, cy, CONTEXT_WIN[0] * d, CONTEXT_WIN[1] * d)
    if kind == "note" and stem_down(sym, bbox, d):
        win = win[::-1]
    return cv2.resize(np.ascontiguousarray(win), (CONTEXT_SHAPE[1], CONTEXT_SHAPE[0]), interpolation=cv2.INTER_AREA)


def make_crop(mode, kind, sym, bbox, d, lab=None, label_id=None):
    """The image a CNN sees for one candidate (uint8, ink = 255)."""
    if mode == "baseline":
        return to_canvas(raw_crop(kind, sym, bbox, d, lab, label_id))
    if mode == "context":
        return context_crop(kind, sym, bbox, d, lab, label_id)
    raise ValueError(mode)


def crop_shape(mode):
    return {"baseline": BASELINE_SHAPE, "context": CONTEXT_SHAPE}[mode]
