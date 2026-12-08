"""Create demo example images: one handwritten MUSCIMA++ page from a development writer and a
synthetic printed melody (plus a simulated phone-photo version of it)."""
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from sheet2sound import config as C  # noqa: E402

OUT = C.ROOT / "examples"
# Twinkle Twinkle Little Star (traditional): (staff position above bottom line E4, beats)
POS = {"C4": -2, "D4": -1, "E4": 0, "F4": 1, "G4": 2, "A4": 3}
MELODY = [("C4", 1), ("C4", 1), ("G4", 1), ("G4", 1), ("A4", 1), ("A4", 1), ("G4", 2),
          ("F4", 1), ("F4", 1), ("E4", 1), ("E4", 1), ("D4", 1), ("D4", 1), ("C4", 2)]


def draw_printed(d=24):
    W, H = 1500, 330
    img = np.full((H, W), 255, np.uint8)
    top = 110
    for i in range(5):
        cv2.line(img, (40, top + i * d), (W - 40, top + i * d), 0, 2)
    bottom = top + 4 * d
    x = 120
    for k, (name, beats) in enumerate(MELODY):
        p = POS[name]
        cy = int(bottom - p * d / 2)
        axes = (int(0.62 * d), int(0.42 * d))
        if beats == 2:
            cv2.ellipse(img, (x, cy), axes, -20, 0, 360, 0, 3)
        else:
            cv2.ellipse(img, (x, cy), axes, -20, 0, 360, 0, -1)
        sx = x + axes[0] - 2
        cv2.line(img, (sx, cy), (sx, cy - int(3.4 * d)), 0, 2)
        if name == "C4":  # ledger line
            cv2.line(img, (x - d, cy), (x + d, cy), 0, 2)
        x += int(beats * 70) + 10
        if k in (3, 6, 10):
            cv2.line(img, (x - 25, top), (x - 25, bottom), 0, 2)
    cv2.line(img, (x, top), (x, bottom), 0, 2)
    return img


def photo_like(img):
    rng = np.random.default_rng(C.SEED)
    h, w = img.shape
    m = cv2.getRotationMatrix2D((w / 2, h / 2), 2.5, 1.0)
    rot = cv2.warpAffine(img, m, (w, h), flags=cv2.INTER_LINEAR, borderValue=255)
    yy, xx = np.mgrid[0:h, 0:w]
    light = 0.65 + 0.35 * (xx / w) * (0.6 + 0.4 * yy / h)
    paper = rot.astype(np.float32) * light + rng.normal(0, 6, (h, w))
    blur = cv2.GaussianBlur(paper, (3, 3), 0)
    return np.clip(blur, 0, 255).astype(np.uint8)


def main():
    OUT.mkdir(exist_ok=True)
    dev_page = "CVC-MUSCIMA_W-01_N-10_D-ideal"  # development writer (not in any test split)
    shutil.copy(C.MUSCIMA_IMG / f"{dev_page}.png", OUT / "handwritten_muscima_W01.png")
    printed = draw_printed()
    cv2.imwrite(str(OUT / "printed_twinkle.png"), printed)
    cv2.imwrite(str(OUT / "photo_twinkle.png"), photo_like(printed))
    print(sorted(p.name for p in OUT.iterdir()))


if __name__ == "__main__":
    main()
