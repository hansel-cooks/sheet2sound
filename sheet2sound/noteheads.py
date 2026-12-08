"""Stage 2a: notehead localization by contour/blob analysis on the staff-removed image, plus
symbol-component candidates (rests, clefs) and augmentation-dot detection."""
import cv2
import numpy as np

from .staff import vertical_run_length


def fill_holes(sym, d):
    """Fill enclosed background regions of notehead size so hollow (half/whole) heads become
    solid blobs. A light closing first seals small gaps in hand-drawn outlines."""
    closed = cv2.morphologyEx(sym, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    bg = (closed == 0).astype(np.uint8)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(bg, connectivity=4)
    h, w = sym.shape
    out = sym.copy()
    lo, hi = 0.04 * d * d, 1.3 * d * d
    for i in range(1, n):
        x, y, bw, bh, area = stats[i]
        if x == 0 or y == 0 or x + bw >= w or y + bh >= h:
            continue
        if lo <= area <= hi and bh <= 1.3 * d and bw <= 2.2 * d:
            out[lab == i] = 255
    return out


def _nearest_staff(staves, cx, cy, d):
    best, best_dist = None, None
    for i, st in enumerate(staves):
        if cx < st.x0 - 2 * d or cx > st.x1 + 2 * d:
            continue
        top, bot = st.line_y(0, cx), st.line_y(4, cx)
        dist = 0.0 if top <= cy <= bot else min(abs(cy - top), abs(cy - bot))
        if best_dist is None or dist < best_dist:
            best, best_dist = i, dist
    return best, best_dist


def _blob_boxes(filled, d):
    """Solid elliptical blobs: an elliptical opening wider than stems, beams and line remnants."""
    k = max(3, int(round(0.45 * d)))
    opened = cv2.morphologyEx(filled, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    contours, _ = cv2.findContours(opened, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out = []
    for c in contours:
        x, y, w, h = cv2.boundingRect(c)
        if w < 0.5 * d or w > 2.2 * d or h < 0.4 * d or h > 3.4 * d:
            continue
        if cv2.contourArea(c) < 0.6 * 0.25 * np.pi * w * min(h, 1.2 * d):
            continue  # not elliptical/solid enough
        out.append((x, y, w, h))
    return out


def _stemless_boxes(sym, d):
    """Contours of notehead-sized components after removing stems and barlines (long vertical
    runs). This keeps heads that writers draw as thin slashes or open loops, which the
    elliptical opening would erase."""
    k = max(5, int(round(2.2 * d)))
    stems = cv2.morphologyEx(sym, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, k)))
    # Only remove stem pixels whose horizontal run is stem-thin; where a head crosses the stem
    # the run is long, so the head is not cut in two.
    hrun = vertical_run_length(sym.T).T
    thin = (hrun > 0) & (hrun <= max(3, int(round(0.25 * d))))
    stems = np.where((stems > 0) & thin, 255, 0).astype(np.uint8)
    rest = cv2.subtract(sym, stems)
    rest = cv2.morphologyEx(rest, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    contours, _ = cv2.findContours(rest, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out = []
    for c in contours:
        x, y, w, h = cv2.boundingRect(c)
        if w < 0.4 * d or w > 2.0 * d or h < 0.35 * d or h > 3.4 * d:
            continue
        if cv2.contourArea(c) < 0.06 * d * d and (rest[y:y + h, x:x + w] > 0).sum() < 0.12 * d * d:
            continue
        out.append((x, y, w, h))
    return out


def notehead_candidates(sym, staves, d):
    """Return list of dicts {bbox, center, staff, hollow} for notehead candidates.

    Union of two contour/blob detectors (solid elliptical blobs after hole filling, and
    notehead-sized components after stem removal). Candidates are filtered by size and aspect
    ratio relative to the staff space; merged vertical stacks (chord clusters) are split by
    height; duplicates are merged. The HOG+SVM stage rejects remaining false positives.
    """
    filled = fill_holes(sym, d)
    boxes = _blob_boxes(filled, d) + _stemless_boxes(sym, d)
    out = []
    for x, y, w, h in boxes:
        n_heads = max(1, int(round(h / (0.8 * d)))) if h > 1.4 * d else 1
        if w / (h / n_heads) > 3.0 or w / (h / n_heads) < 0.4:
            continue
        for j in range(n_heads):
            yy0 = y + int(round(j * h / n_heads))
            yy1 = y + int(round((j + 1) * h / n_heads))
            cx, cy = x + w / 2.0, (yy0 + yy1) / 2.0
            if any(abs(cx - o["center"][0]) < 0.45 * d and abs(cy - o["center"][1]) < 0.45 * d for o in out):
                continue
            s, dist = _nearest_staff(staves, cx, cy, d)
            if s is None or dist > 4.5 * d:
                continue
            hollow = (sym[yy0:yy1, x:x + w] > 0).mean() < 0.55
            out.append({"bbox": (x, yy0, x + w, yy1), "center": (cx, cy), "staff": s, "hollow": hollow})
    return out


def component_candidates(sym, staves, d):
    """Connected components in the staff band that could be rests or clefs."""
    n, lab, stats, _ = cv2.connectedComponentsWithStats(sym, connectivity=8)
    out = []
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        if h < 0.35 * d or h > 9 * d or w < 0.25 * d or w > 4.5 * d or area < 0.08 * d * d:
            continue
        cx, cy = x + w / 2.0, y + h / 2.0
        s, dist = _nearest_staff(staves, cx, cy, d)
        if s is None or dist > 2.0 * d:
            continue
        out.append({"bbox": (x, y, x + w, y + h), "center": (cx, cy), "staff": s, "label_id": i})
    return out, lab


def find_dot(sym, bbox, d, search_right=1.4):
    """Augmentation dot: small compact blob just right of a notehead/rest, roughly level with it."""
    x0, y0, x1, y1 = bbox
    cy = (y0 + y1) / 2.0
    wx0, wx1 = int(x1 + 0.1 * d), int(x1 + search_right * d)
    wy0, wy1 = int(cy - 0.75 * d), int(cy + 0.75 * d)
    h, w = sym.shape
    wx0, wx1, wy0, wy1 = max(0, wx0), min(w, wx1), max(0, wy0), min(h, wy1)
    if wx1 <= wx0 or wy1 <= wy0:
        return False
    win = sym[wy0:wy1, wx0:wx1]
    n, lab, stats, _ = cv2.connectedComponentsWithStats(win, connectivity=8)
    for i in range(1, n):
        x, y, bw, bh, area = stats[i]
        if 0.12 * d <= bw <= 0.6 * d and 0.12 * d <= bh <= 0.6 * d and 0.6 <= bw / max(1, bh) <= 1.7:
            # must not be cut by the window border (i.e. part of a bigger symbol)
            if x > 0 and y > 0 and x + bw < win.shape[1] and y + bh < win.shape[0]:
                if area >= 0.5 * bw * bh:
                    return True
    return False
