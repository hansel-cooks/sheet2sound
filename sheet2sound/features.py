"""HOG feature extraction over normalized symbol crops.

Two crop builders produce the same canonical form for page symbols and HOMUS samples:
  * note_crop: ink connected to a notehead inside a window that covers its stem and
    flags/beams, flipped so the head is at the bottom (stem up);
  * component_crop: the ink of a whole component (rests, clefs, other symbols).
The crop is padded to the canvas aspect ratio, resized, and described with HOG.
"""
import cv2
import numpy as np
from skimage.feature import hog

CANVAS_W, CANVAS_H = 32, 64
HOG_PARAMS = dict(orientations=9, pixels_per_cell=(8, 8), cells_per_block=(2, 2), block_norm="L2-Hys")


def _tight(ink):
    ys, xs = np.nonzero(ink)
    if len(xs) == 0:
        return ink[:1, :1], (0, 0, 1, 1)
    x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
    return ink[y0:y1, x0:x1], (x0, y0, x1, y1)


def to_canvas(crop):
    """Pad to the canvas aspect ratio (centred) and resize to CANVAS_W x CANVAS_H."""
    h, w = crop.shape
    target = CANVAS_W / CANVAS_H
    if w / h > target:
        nh = int(round(w / target))
        pad = nh - h
        crop = np.pad(crop, ((pad // 2, pad - pad // 2), (0, 0)))
    else:
        nw = int(round(h * target))
        pad = nw - w
        crop = np.pad(crop, ((0, 0), (pad // 2, pad - pad // 2)))
    crop = np.pad(crop, 2)
    return cv2.resize(crop, (CANVAS_W, CANVAS_H), interpolation=cv2.INTER_AREA)


def note_crop(sym, head_bbox, d):
    """Ink connected to the notehead within a stem/flag window; head at the bottom."""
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
    # Hollow heads may not be one component with the stem after binarization; always include
    # the head box itself.
    ink[max(0, hy0 - wy0):hy1 - wy0, max(0, hx0 - wx0):hx1 - wx0] |= hb >= 0
    ink &= win > 0
    crop, (x0, y0, x1, y1) = _tight(ink.astype(np.uint8) * 255)
    head_cy = cy - wy0
    if head_cy < (y0 + y1) / 2.0:  # head in the upper half -> stem down -> flip
        crop = crop[::-1]
    return crop


def component_crop(sym_or_mask, bbox, label_img=None, label_id=None):
    x0, y0, x1, y1 = bbox
    if label_img is not None:
        ink = (label_img[y0:y1, x0:x1] == label_id).astype(np.uint8) * 255
    else:
        ink = sym_or_mask[y0:y1, x0:x1]
    return _tight(ink)[0]


def homus_canonical(img, is_note):
    """HOMUS notes have no head annotation: the head is taken to be the end of the symbol with
    more ink (filled or looped head vs thin stem), then flipped to the bottom like page notes."""
    crop = _tight(img)[0]
    if is_note:
        h = crop.shape[0]
        top = (crop[: int(0.35 * h)] > 0).sum()
        bot = (crop[int(0.65 * h):] > 0).sum()
        if top > bot:
            crop = crop[::-1]
    return crop


def hog_features(crop):
    can = to_canvas(crop).astype(np.float32) / 255.0
    f = hog(can, **HOG_PARAMS)
    h, w = crop.shape
    extra = np.array([np.log(max(w, 1) / max(h, 1)), (crop > 0).mean()], np.float32)
    return np.concatenate([f.astype(np.float32), extra])
