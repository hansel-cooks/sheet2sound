"""Stage 1b: staff-line detection with the probabilistic Hough Line Transform, grouping of
line segments into five-line staves, and staff-line removal.

Lines are detected per vertical strip so that slightly curved or wavy staves (handwriting,
phone photos, CVC-MUSCIMA distortions) are followed piecewise instead of being forced onto a
single straight line.
"""
from dataclasses import dataclass, field

import cv2
import numpy as np


@dataclass
class Staff:
    xs: np.ndarray            # strip centres where the staff was observed
    ys: np.ndarray            # (5, len(xs)) line y-coordinates, top line first
    x0: int = 0               # horizontal extent of the staff
    x1: int = 0
    line_thickness: int = 1
    meta: dict = field(default_factory=dict)

    def line_y(self, i, x):
        """Piecewise-linear through the strip observations, extrapolated linearly (from the two
        outermost observations) so curved staves stay on the line beyond the last strip."""
        xs, ys = self.xs, self.ys[i]
        y = np.interp(x, xs, ys)
        if len(xs) >= 2:
            x = np.asarray(x, np.float64)
            lo, hi = x < xs[0], x > xs[-1]
            # slope from observations ~3 staff spaces apart (dense refined staves are noisy
            # point to point)
            j = int(np.clip(np.searchsorted(xs, xs[0] + 90), 1, len(xs) - 1))
            sl = (ys[j] - ys[0]) / max(1e-6, xs[j] - xs[0])
            j = int(np.clip(np.searchsorted(xs, xs[-1] - 90), 0, len(xs) - 2))
            sh = (ys[-1] - ys[j]) / max(1e-6, xs[-1] - xs[j])
            y = np.where(lo, ys[0] + sl * (x - xs[0]), y)
            y = np.where(hi, ys[-1] + sh * (x - xs[-1]), y)
        return y

    def space_at(self, x):
        return (self.line_y(4, x) - self.line_y(0, x)) / 4.0

    @property
    def space(self):
        return float(np.median((self.ys[4] - self.ys[0]) / 4.0))

    @property
    def top(self):
        return float(self.ys[0].min())

    @property
    def bottom(self):
        return float(self.ys[4].max())

    @property
    def center_y(self):
        return float(self.ys[2].mean())

    def position(self, x, y):
        """Vertical position in half staff-spaces above the bottom line (bottom line = 0,
        first space = 1, ..., top line = 8; ledger positions extend the scale)."""
        half = self.space_at(x) / 2.0
        return (self.line_y(4, x) - y) / half


def staff_line_candidates(bw, t, d, runlen=None):
    """Thin ink only: pixels whose vertical run is at most ~2 line thicknesses. This drops
    stems, note heads, beams and most text while keeping staff lines at any (moderate) slope,
    unlike a horizontal opening, which only keeps perfectly horizontal lines."""
    if runlen is None:
        runlen = vertical_run_length(bw)
    thin = (runlen > 0) & (runlen <= max(2 * t + 1, t + 3))
    cand = np.where(thin, 255, 0).astype(np.uint8)
    # A closing of about one staff space bridges interruptions (dotted/broken lines; a closing
    # never deletes pixels, so it is harmless for sloped lines), then a short horizontal
    # opening removes isolated specks and vertical fragments.
    cand = cv2.morphologyEx(cand, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (max(3, d), 1)))
    return cv2.morphologyEx(cand, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (max(3, d // 4), 1)))


def hough_segments(cand, d, max_angle=20):
    segs = cv2.HoughLinesP(cand, 1, np.pi / 360, threshold=max(20, int(1.5 * d)),
                           minLineLength=max(20, 2 * d), maxLineGap=max(3, d // 2))
    if segs is None:
        return np.zeros((0, 4), np.float32)
    s = segs.reshape(-1, 4).astype(np.float32)
    swap = s[:, 0] > s[:, 2]
    s[swap] = s[swap][:, [2, 3, 0, 1]]
    ang = np.degrees(np.arctan2(s[:, 3] - s[:, 1], s[:, 2] - s[:, 0]))
    return s[np.abs(ang) < max_angle]


def _cluster_1d(ys, ws, tol):
    order = np.argsort(ys)
    ys, ws = ys[order], ws[order]
    out, cur_y, cur_w = [], [ys[0]], [ws[0]]
    for y, w in zip(ys[1:], ws[1:]):
        if y - cur_y[-1] <= tol:
            cur_y.append(y)
            cur_w.append(w)
        else:
            out.append((np.average(cur_y, weights=cur_w), sum(cur_w)))
            cur_y, cur_w = [y], [w]
    out.append((np.average(cur_y, weights=cur_w), sum(cur_w)))
    return out


def _group_staves(lines, d):
    """Chain consecutive lines whose gaps are ~one staff space into 5-line staves.
    One missing line (gap ~2 spaces) is tolerated and interpolated."""
    ys = [y for y, _ in lines]
    ws = [w for _, w in lines]
    cands = []
    for i in range(len(ys)):
        chain, gap, j, missing, real = [ys[i]], d, i, 0, [i]
        while len(chain) < 5:
            best, best_err, best_k = None, None, None
            for k in range(j + 1, len(ys)):
                g = ys[k] - chain[-1]
                if g > 2.4 * gap:
                    break
                for mult in (1, 2):
                    err = abs(g - mult * gap)
                    if err < 0.28 * gap * mult and (best_err is None or err < best_err):
                        best, best_err, best_k = mult, err, k
            if best is None:
                break
            if best == 2:
                if missing or len(chain) == 4:
                    break
                missing += 1
                chain.append((chain[-1] + ys[best_k]) / 2)
            if len(chain) < 5:
                chain.append(ys[best_k])
                real.append(best_k)
            gap = (chain[-1] - chain[0]) / (len(chain) - 1)
            j = best_k
        if len(chain) == 5:
            gaps = np.diff(chain)
            cv = gaps.std() / gaps.mean()
            # Staff lines are long and evenly spaced; stray beams/slurs are short, so a chain
            # that starts on one scores lower than the chain made of the real five lines.
            score = sum(ws[k] for k in real) * (0.8 if missing else 1.0) * max(0.0, 1 - 3 * cv)
            cands.append((score, np.array(chain)))
    staves = []
    for score, chain in sorted(cands, key=lambda c: -c[0]):
        if score <= 0:
            continue
        lo, hi = chain[0] - 0.5 * d, chain[-1] + 0.5 * d
        if all(hi < s[0] - 0.5 * d or lo > s[-1] + 0.5 * d for s in staves):
            staves.append(chain)
    return sorted(staves, key=lambda s: s[0])


def detect_staves(bw, t, d, n_strips=None):
    """Return a list of Staff objects (top to bottom) and debug data."""
    h, w = bw.shape
    runlen = vertical_run_length(bw)
    cand = staff_line_candidates(bw, t, d, runlen)
    segs = hough_segments(cand, d)
    if n_strips is None:
        n_strips = int(np.clip(w // (5 * d), 8, 60))
    edges = np.linspace(0, w, n_strips + 1)
    centers = (edges[:-1] + edges[1:]) / 2

    per_strip = []
    for cx in centers:
        m = (segs[:, 0] <= cx) & (segs[:, 2] >= cx)
        s = segs[m]
        if len(s) == 0:
            per_strip.append([])
            continue
        frac = (cx - s[:, 0]) / np.maximum(1e-6, s[:, 2] - s[:, 0])
        ys = s[:, 1] + frac * (s[:, 3] - s[:, 1])
        ws = s[:, 2] - s[:, 0]
        lines = _cluster_1d(ys, ws, max(3.0, min(0.25 * d, 0.5 * (d - t))))
        per_strip.append(_group_staves(lines, d))

    # Link staves across strips, propagating outward from the strip with most staves.
    ref = int(np.argmax([len(s) for s in per_strip])) if per_strip else 0
    tracks = [{ref: st} for st in per_strip[ref]] if per_strip and per_strip[ref] else []

    def predict(tr, k):
        """Expected staff centre at strip k from a least-squares line through the (up to) five
        observations nearest to k: follows curved/rotated staves without amplifying a single
        bad observation the way two-point extrapolation does."""
        near = sorted(tr.keys(), key=lambda q: abs(q - k))[:5]
        cs = np.array([tr[q].mean() for q in near])
        if len(near) < 3:
            return float(np.median(cs))
        a, b = np.polyfit(np.array(near, float), cs, 1)
        return a * k + b

    def link(order):
        for k in order:
            taken = set()
            for st in per_strip[k]:
                c = st.mean()
                best, best_dist = None, 1.5 * d
                for ti, tr in enumerate(tracks):
                    if ti in taken or k in tr:
                        continue
                    dist = abs(predict(tr, k) - c)
                    if dist < best_dist:
                        best, best_dist = ti, dist
                if best is None:
                    tracks.append({k: st})
                    taken.add(len(tracks) - 1)
                else:
                    tracks[best][k] = st
                    taken.add(best)

    link(range(ref + 1, n_strips))
    link(range(ref - 1, -1, -1))

    staves = []
    for tr in tracks:
        if len(tr) < max(3, n_strips // 4):
            continue
        ks = sorted(tr)
        st = Staff(xs=centers[ks], ys=np.stack([tr[k] for k in ks], axis=1), line_thickness=t)
        _set_extent(st, cand, t)
        staves.append(st)

    staves = _dedupe(sorted(staves, key=lambda s: s.center_y), d)
    for st in staves:
        _refine(st, cand, d)
        st.line_thickness = _staff_thickness(st, runlen, t)
    return staves, {"candidates": cand, "segments": segs, "strip_centers": centers, "runlen": runlen}


def _refine(st, cand, d, step=4):
    """Line tracking: snap each line, column by column, to the nearest thin-ink pixel within
    0.3 staff spaces of the strip estimate, then median-smooth along x. The staff is then
    represented densely, which follows wavy and curved lines between strip centres."""
    from scipy.ndimage import median_filter
    h, w = cand.shape
    xs = np.arange(max(0, st.x0), min(w, st.x1 + 1), step)
    if len(xs) < 4:
        return
    R = max(3, int(round(0.2 * d)))
    offs = np.arange(-R, R + 1)
    order = offs[np.argsort(np.abs(offs), kind="stable")]  # 0, -1, 1, -2, 2, ...
    new = []
    for i in range(5):
        y0 = st.line_y(i, xs)
        yi = np.round(y0).astype(int)
        best = np.full(len(xs), np.nan)
        for o in order:
            yy = np.clip(yi + o, 0, h - 1)
            hit = (cand[yy, xs] > 0) & np.isnan(best)
            best[hit] = o
        ok = ~np.isnan(best)
        if ok.sum() < 0.2 * len(xs):
            new.append(y0)
            continue
        best = np.interp(np.arange(len(xs)), np.where(ok)[0], best[ok])
        k = max(3, int(2 * d / step) | 1)
        new.append(yi + median_filter(best, size=k, mode="nearest"))
    st.xs, st.ys = xs.astype(np.float64), np.stack(new)


def _staff_thickness(st, runlen, t):
    """Per-staff line thickness (median vertical run on the detected lines), so pages whose
    staves differ in line thickness are removed correctly."""
    h, w = runlen.shape
    xs = np.arange(max(0, st.x0), min(w, st.x1), 4)
    vals = []
    for i in range(5):
        ys = np.clip(np.round(st.line_y(i, xs)).astype(int), 0, h - 1)
        r = runlen[ys, xs]
        vals.append(r[(r > 0) & (r <= 4 * t + 4)])
    v = np.concatenate(vals)
    return int(np.median(v)) if len(v) else t


def _set_extent(st, cand, t):
    """Horizontal extent = columns where at least 3 of the 5 lines have candidate ink nearby."""
    h, w = cand.shape
    xs = np.arange(w)
    hits = np.zeros(w, np.int32)
    for i in range(5):
        y = np.round(st.line_y(i, xs)).astype(int)
        near = np.zeros(w, bool)
        for off in range(-t - 1, t + 2):
            yy = np.clip(y + off, 0, h - 1)
            near |= cand[yy, xs] > 0
        hits += near
    ok = hits >= 3
    # Close small gaps (barlines, interrupted lines) before taking the outermost run.
    k = max(3, int(2 * st.space))
    ok = np.convolve(ok.astype(np.int32), np.ones(k, np.int32), "same") > 0
    idx = np.where(ok)[0]
    if len(idx):
        st.x0, st.x1 = int(idx[0]), int(idx[-1])
    else:
        st.x0, st.x1 = int(st.xs[0]), int(st.xs[-1])


def _dedupe(staves, d):
    """Overlapping staves (vertically) are the same staff seen with a line offset; keep the one
    supported by more strips."""
    out = []
    for s in sorted(staves, key=lambda s: -len(s.xs)):
        if all(s.bottom + 0.5 * d < o.top or s.top - 0.5 * d > o.bottom for o in out):
            out.append(s)
    return sorted(out, key=lambda s: s.center_y)


def vertical_run_length(bw):
    """Length of the vertical ink run each pixel belongs to (0 for background)."""
    ink = (bw > 0).astype(np.int32)
    h, w = ink.shape
    up = np.zeros_like(ink)
    down = np.zeros_like(ink)
    up[0] = ink[0]
    for y in range(1, h):
        up[y] = (up[y - 1] + 1) * ink[y]
    down[h - 1] = ink[h - 1]
    for y in range(h - 2, -1, -1):
        down[y] = (down[y + 1] + 1) * ink[y]
    return np.where(ink > 0, up + down - 1, 0)


def staff_line_mask(bw, staves, t, runlen=None):
    """Pixels classified as staff line: within half a line thickness (+tolerance) of a detected
    line and part of a thin vertical run, so symbols crossing the line are preserved."""
    h, w = bw.shape
    if runlen is None:
        runlen = vertical_run_length(bw)
    mask = np.zeros((h, w), bool)
    for st in staves:
        ts = st.line_thickness or t
        max_run = max(ts + 3, int(round(1.8 * ts)))
        r = ts // 2 + 2
        xs = np.arange(max(0, st.x0 - st.space), min(w, st.x1 + st.space + 1)).astype(int)
        for i in range(5):
            y = np.round(st.line_y(i, xs)).astype(int)
            for off in range(-r, r + 1):
                yy = np.clip(y + off, 0, h - 1)
                sel = (runlen[yy, xs] > 0) & (runlen[yy, xs] <= max_run)
                mask[yy[sel], xs[sel]] = True
    return mask


def remove_staff_lines(bw, staves, t, runlen=None):
    mask = staff_line_mask(bw, staves, t, runlen)
    out = bw.copy()
    out[mask] = 0
    return out, mask
