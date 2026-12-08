"""Compact CNN symbol classifier (PyTorch), a drop-in alternative to the HOG + SVM classifier.

Architecture: three blocks of [conv3x3-BN-ReLU] x2 + 2x2 max-pool (32, 64, 128 channels),
global average pooling, dropout, and a linear layer over the 13 classes of config.CLASSES.
~0.29 M parameters (~1.1 MB). Input is one ink-on-black channel scaled to [0, 1]:
32x64 for "baseline" crops (identical to the HOG canvas) or 32x96 for "context" crops.

The checkpoint stores the class list, crop mode and input shape, and inference refuses a
checkpoint whose class list differs from config.CLASSES, so labels always map to the names
the pitch/duration/MIDI code expects.
"""
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import config as C
from .crops import crop_shape, make_crop


def _block(cin, cout):
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
        nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
        nn.MaxPool2d(2))


class SymbolCNN(nn.Module):
    def __init__(self, n_classes=len(C.CLASSES), widths=(32, 64, 128), dropout=0.3):
        super().__init__()
        chans = (1,) + tuple(widths)
        self.features = nn.Sequential(*[_block(a, b) for a, b in zip(chans[:-1], chans[1:])])
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(widths[-1], n_classes))

    def forward(self, x):
        x = self.features(x)
        return self.head(F.adaptive_avg_pool2d(x, 1).flatten(1))


def to_tensor(imgs):
    """uint8 crops (N, H, W), ink = 255 -> float tensor (N, 1, H, W) in [0, 1]. Used by both
    training and inference."""
    a = np.asarray(imgs, np.float32) / 255.0
    return torch.from_numpy(a).unsqueeze(1)


def augment(x, gen=None, thick_p=0.2):
    """Training-only augmentation that keeps a symbol's meaning: small rotation (+-4 deg), scale
    (0.92-1.08) and shift (+-5 %), and with probability thick_p each a 1-px stroke thickening or
    thinning (thick_p=0 disables it). No flips:
    the canonical crop puts the head at the bottom and flag direction must not change."""
    b = x.shape[0]
    dev = x.device
    ang = (torch.rand(b, generator=gen, device=dev) * 2 - 1) * (4 * np.pi / 180)
    sc = 0.92 + torch.rand(b, generator=gen, device=dev) * 0.16
    tx = (torch.rand(b, generator=gen, device=dev) * 2 - 1) * 0.05
    ty = (torch.rand(b, generator=gen, device=dev) * 2 - 1) * 0.05
    cos, sin = torch.cos(ang) / sc, torch.sin(ang) / sc
    theta = torch.stack([torch.stack([cos, -sin, tx], 1), torch.stack([sin, cos, ty], 1)], 1)
    grid = F.affine_grid(theta, x.shape, align_corners=False)
    x = F.grid_sample(x, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
    r = torch.rand(b, 1, 1, 1, generator=gen, device=dev)
    dil = F.max_pool2d(x, 3, 1, 1)
    ero = -F.max_pool2d(-x, 3, 1, 1)
    return torch.where(r < thick_p, dil, torch.where(r < 2 * thick_p, ero, x))


def save_checkpoint(path, model, mode, meta):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "classes": list(C.CLASSES), "mode": mode,
                "input_shape": list(crop_shape(mode)), "widths": [32, 64, 128], "meta": meta}, path)


class CNNClassifier:
    name = "cnn"

    def __init__(self, path, threads=None):
        ck = torch.load(path, map_location="cpu", weights_only=False)
        if list(ck["classes"]) != list(C.CLASSES):
            raise ValueError(f"checkpoint classes {ck['classes']} do not match config.CLASSES")
        self.mode = ck["mode"]
        self.meta = ck.get("meta", {})
        self.model = SymbolCNN(len(C.CLASSES), tuple(ck.get("widths", (32, 64, 128))))
        self.model.load_state_dict(ck["state_dict"])
        self.model.eval()
        self.classes = np.array(C.CLASSES, dtype=object)
        self.path = str(path)
        if threads:
            torch.set_num_threads(threads)

    @torch.no_grad()
    def predict_images(self, imgs, batch=512):
        if len(imgs) == 0:
            return np.array([], dtype=object)
        out = []
        for i in range(0, len(imgs), batch):
            out.append(self.model(to_tensor(imgs[i:i + batch])).argmax(1).numpy())
        return self.classes[np.concatenate(out)]

    def predict_candidates(self, sym, d, items, lab=None):
        """items: dicts with kind ('note'|'comp'|'region'), bbox and optional label_id."""
        if not items:
            return np.array([], dtype=object)
        imgs = np.stack([make_crop(self.mode, it["kind"], sym, it["bbox"], d, lab, it.get("label_id"))
                         for it in items])
        return self.predict_images(imgs)
