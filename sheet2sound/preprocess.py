"""Stage 1a: grayscale conversion, adaptive binarization and Hough-based de-skewing."""
import cv2
import numpy as np


def to_gray(img):
    if img.ndim == 3:
        if img.shape[2] == 4:
            img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return img


def limit_size(gray, max_side=3600):
    """Phone photos can be 4000+ px; cap the long side so processing time stays bounded."""
    h, w = gray.shape
    s = max_side / max(h, w)
    if s < 1:
        # Binary scans must stay binary: area interpolation would create grey edges that the
        # adaptive threshold then thickens.
        interp = cv2.INTER_NEAREST if len(np.unique(gray[::7, ::7])) <= 2 else cv2.INTER_AREA
        gray = cv2.resize(gray, (int(w * s), int(h * s)), interpolation=interp)
    return gray


def binarize(gray):
    """Return ink mask (uint8, ink=255).

    Already-binary inputs (dataset scans) are only polarity-normalized. Photos are lightly
    denoised and thresholded with a Gaussian adaptive threshold to compensate for uneven light.
    """
    vals = np.unique(gray)
    if len(vals) <= 2:
        ink_val = vals[0] if (gray == vals[0]).mean() < 0.5 else vals[-1]
        return np.where(gray == ink_val, 255, 0).astype(np.uint8)
    g = cv2.GaussianBlur(gray, (3, 3), 0)
    # The window must be larger than a filled notehead (else its interior turns white) but local
    # enough to follow lighting gradients: a global Otsu pass estimates the staff spacing d and
    # the adaptive window is set to ~4d.
    _, rough = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    _, d = run_lengths(rough)
    block = max(15, (4 * d) | 1)
    bw = cv2.adaptiveThreshold(g, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, block, 15)
    # Drop isolated specks produced by paper texture.
    bw = cv2.morphologyEx(bw, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    return bw


def run_lengths(bw):
    """Staff-line thickness = most frequent vertical ink run; staff-line distance = thickness +
    most frequent vertical white run (the standard OMR scale estimates)."""
    col = (bw > 0).astype(np.int8)
    h, w = col.shape
    ink_hist = np.zeros(h + 2, np.int64)
    gap_hist = np.zeros(h + 2, np.int64)
    step = max(1, w // 400)
    for x in range(0, w, step):
        c = col[:, x]
        d = np.diff(np.concatenate(([0], c, [0])))
        starts, ends = np.where(d == 1)[0], np.where(d == -1)[0]
        if len(starts) < 2:
            continue
        np.add.at(ink_hist, ends - starts, 1)
        np.add.at(gap_hist, starts[1:] - ends[:-1], 1)
    line_t = int(np.argmax(ink_hist[1:]) + 1)
    gap_hist[:3] = 0  # single-pixel gaps are noise / anti-aliasing
    space_d = line_t + int(np.argmax(gap_hist))
    return max(1, line_t), max(4, space_d)


def estimate_skew(bw, space_d):
    """Median angle (degrees) of long near-horizontal Hough segments."""
    lines = cv2.HoughLinesP(bw, 1, np.pi / 720, threshold=200,
                            minLineLength=max(100, bw.shape[1] // 6), maxLineGap=space_d)
    if lines is None:
        return 0.0
    ang = []
    for x1, y1, x2, y2 in lines.reshape(-1, 4):
        a = np.degrees(np.arctan2(y2 - y1, x2 - x1))
        if abs(a) < 15:
            ang.append(a)
    return float(np.median(ang)) if ang else 0.0


def rotation_matrix(shape, angle):
    """Rotation about the image centre onto a canvas large enough to keep every corner."""
    h, w = shape[:2]
    m = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    cos, sin = abs(m[0, 0]), abs(m[0, 1])
    nw, nh = int(np.ceil(h * sin + w * cos)), int(np.ceil(h * cos + w * sin))
    m[0, 2] += nw / 2 - w / 2
    m[1, 2] += nh / 2 - h / 2
    return m, (nw, nh)


def warp(img, m, size, border=0, binary=False):
    out = cv2.warpAffine(img, m, size, flags=cv2.INTER_LINEAR, borderValue=border)
    return np.where(out > 127, 255, 0).astype(np.uint8) if binary else out


def unwarp(img, m, orig_shape):
    """Map an image in the de-skewed frame back to the original frame (nearest neighbour)."""
    inv = cv2.invertAffineTransform(m)
    return cv2.warpAffine(img, inv, (orig_shape[1], orig_shape[0]), flags=cv2.INTER_NEAREST, borderValue=0)


def preprocess(img):
    """Full Stage-1a chain. Returns dict with gray, binary (ink=255), skew angle, scale estimates
    and the affine transform from the (size-limited) input frame to the de-skewed frame."""
    gray = limit_size(to_gray(img))
    in_shape = gray.shape
    bw = binarize(gray)
    if len(np.unique(gray[::7, ::7])) <= 2:
        gray = 255 - bw  # binary scans may store ink as white; show dark ink on white paper
    t, d = run_lengths(bw)
    angle = estimate_skew(bw, d)
    m = np.array([[1, 0, 0], [0, 1, 0]], np.float64)
    if abs(angle) > 0.2:
        m, size = rotation_matrix(bw.shape, angle)
        bw = warp(bw, m, size, 0, binary=True)
        gray = warp(gray, m, size, 255)
        t, d = run_lengths(bw)
    return {"gray": gray, "binary": bw, "skew_deg": angle, "line_thickness": t, "staff_space": d,
            "affine": m, "input_shape": in_shape}
