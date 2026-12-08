"""Train the compact CNN symbol classifier on data/features/crops.npz.

Model selection: the epoch with the best validation macro-F1 (validation writers are disjoint
from train and test writers; see results/cnn/splits.json). The test split is never loaded here.
Class imbalance: cross-entropy with 'balanced' class weights n / (k * n_c), the same weighting
the SVM uses (class_weight='balanced'), so the two classifiers optimise comparable objectives.

  python scripts/train_cnn.py --mode baseline            # MUSCIMA++ + HOMUS, 32x64 crops
  python scripts/train_cnn.py --mode context             # MUSCIMA++ only, 32x96 crops
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import f1_score

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from sheet2sound import config as C  # noqa: E402
from sheet2sound.cnn import SymbolCNN, augment, save_checkpoint, to_tensor  # noqa: E402

CROPS = C.DATA / "features" / "crops.npz"


def load_split(z, mode, split, datasets):
    m = (z["split"] == split) & np.isin(z["dataset"], datasets)
    if mode == "context":
        m &= z["has_ctx"]
    imgs = z["base"][m] if mode == "baseline" else z["ctx"][m]
    y = np.array([C.CLASSES.index(c) for c in z["y"][m]], np.int64)
    return imgs, y, z["dataset"][m]


@torch.no_grad()
def evaluate(model, imgs, y, weights, batch=1024):
    model.eval()
    logits = torch.cat([model(to_tensor(imgs[i:i + batch])) for i in range(0, len(imgs), batch)])
    yt = torch.from_numpy(y)
    loss = F.cross_entropy(logits, yt, weight=weights).item()
    pred = logits.argmax(1).numpy()
    present = sorted(set(y.tolist()))
    return loss, float((pred == y).mean()), float(f1_score(y, pred, labels=present, average="macro", zero_division=0)), pred


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["baseline", "context"], default="baseline")
    ap.add_argument("--datasets", default=None, help="comma list; default MUSCIMA++,HOMUS (baseline) or MUSCIMA++ (context)")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--patience", type=int, default=5)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--thick-p", type=float, default=0.2, help="stroke dilate/erode probability each (0 = off)")
    ap.add_argument("--seed", type=int, default=C.SEED)
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--max-train", type=int, default=0, help="subsample training set (smoke tests)")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    if a.threads:
        torch.set_num_threads(a.threads)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    datasets = a.datasets.split(",") if a.datasets else (["MUSCIMA++", "HOMUS"] if a.mode == "baseline" else ["MUSCIMA++"])
    out = (Path(a.out) if a.out else C.MODELS / f"cnn_{a.mode}.pt").resolve()

    z = np.load(CROPS)
    Xtr, ytr, _ = load_split(z, a.mode, "train", datasets)
    Xva, yva, dva = load_split(z, a.mode, "val", datasets)
    if a.max_train and len(ytr) > a.max_train:
        idx = np.random.default_rng(a.seed).choice(len(ytr), a.max_train, replace=False)
        Xtr, ytr = Xtr[idx], ytr[idx]
    counts = np.bincount(ytr, minlength=len(C.CLASSES)).astype(np.float64)
    present = counts > 0
    w = np.zeros(len(C.CLASSES))
    w[present] = counts.sum() / (present.sum() * counts[present])
    weights = torch.tensor(w, dtype=torch.float32)
    print(f"mode={a.mode} datasets={datasets} train={len(ytr)} val={len(yva)} device={device} "
          f"threads={torch.get_num_threads()}")

    model = SymbolCNN().to(device)
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs)
    gen = torch.Generator().manual_seed(a.seed)
    Xtr_t, ytr_t = to_tensor(Xtr), torch.from_numpy(ytr)

    log, best, best_epoch, bad = [], -1.0, -1, 0
    for ep in range(1, a.epochs + 1):
        model.train()
        t0 = time.perf_counter()
        perm = torch.randperm(len(ytr_t), generator=gen)
        tot, correct, n = 0.0, 0, 0
        all_pred, all_true = [], []
        for i in range(0, len(perm), a.batch):
            idx = perm[i:i + a.batch]
            xb = augment(Xtr_t[idx], gen, a.thick_p).to(device)
            yb = ytr_t[idx].to(device)
            logits = model(xb)
            loss = F.cross_entropy(logits, yb, weight=weights.to(device))
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += loss.item() * len(idx)
            p = logits.argmax(1)
            correct += (p == yb).sum().item()
            n += len(idx)
            all_pred.append(p.cpu().numpy())
            all_true.append(yb.cpu().numpy())
        sched.step()
        tp, tt = np.concatenate(all_pred), np.concatenate(all_true)
        tr_f1 = f1_score(tt, tp, labels=sorted(set(tt.tolist())), average="macro", zero_division=0)
        va_loss, va_acc, va_f1, va_pred = evaluate(model.cpu(), Xva, yva, weights)
        model.to(device)
        per_ds = {ds: float(f1_score(yva[dva == ds], va_pred[dva == ds], labels=sorted(set(yva[dva == ds].tolist())),
                                     average="macro", zero_division=0)) for ds in sorted(set(dva))}
        rec = {"epoch": ep, "train_loss": tot / n, "train_acc": correct / n, "train_macro_f1": float(tr_f1),
               "val_loss": va_loss, "val_acc": va_acc, "val_macro_f1": va_f1, "val_macro_f1_per_dataset": per_ds,
               "lr": sched.get_last_lr()[0], "seconds": time.perf_counter() - t0}
        log.append(rec)
        print(f"ep {ep:2d} train loss {rec['train_loss']:.3f} acc {rec['train_acc']:.3f} F1 {tr_f1:.3f} | "
              f"val loss {va_loss:.3f} acc {va_acc:.3f} F1 {va_f1:.3f} {per_ds} | {rec['seconds']:.0f}s", flush=True)
        if va_f1 > best:
            best, best_epoch, bad = va_f1, ep, 0
            save_checkpoint(out, model.cpu(), a.mode, {
                "epoch": ep, "val_macro_f1": va_f1, "datasets": datasets, "n_train": int(len(ytr)),
                "n_val": int(len(yva)), "params": n_params, "seed": a.seed, "lr": a.lr, "wd": a.wd,
                "batch": a.batch, "thick_p": a.thick_p, "class_weights": w.tolist()})
            model.to(device)
        else:
            bad += 1
            if bad >= a.patience:
                print(f"early stop: no val improvement for {a.patience} epochs")
                break

    res = C.RESULTS / "cnn"
    res.mkdir(parents=True, exist_ok=True)
    (res / f"train_{out.stem.replace('cnn_', '')}.json").write_text(json.dumps({
        "mode": a.mode, "datasets": datasets, "best_epoch": best_epoch, "best_val_macro_f1": best,
        "params": n_params, "checkpoint": str(out.relative_to(C.ROOT)), "args": vars(a),
        "class_counts_train": dict(zip(C.CLASSES, counts.astype(int).tolist())), "epochs": log}, indent=1))
    print(f"best val macro-F1 {best:.4f} at epoch {best_epoch}; saved {out}")


if __name__ == "__main__":
    main()
