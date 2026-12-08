# Deep-learning symbol classifier (CNN)

The CNN is an optional replacement for the HOG + SVM classifier in Stage 2. Everything else in
the pipeline (staff detection, notehead candidates, pitch, sequencing, MIDI, audio, the web app)
is unchanged, and the classical classifier remains the default.

## How it works, in simple terms

Every notehead or symbol candidate is cut out of the staff-removed page as a small grey image.
The CNN looks at that image through three stages of small 3x3 filters; each stage learns stroke
patterns (edges, then flags, beams, filled vs hollow heads, then whole symbol shapes) and halves
the resolution. The last stage is averaged into 128 numbers and a final layer turns them into a
score for each of the 13 classes (whole...sixteenth note, four rest shapes, three clefs,
*other*). The highest score wins. Unlike HOG + SVM, the filters are learned from the training
crops instead of being hand-designed.

Two crop types are supported (`sheet2sound/crops.py`, shared by training and inference):

| Crop | Size | What it contains | Training data |
|---|---|---|---|
| **baseline** | 32x64 | exactly the canvas the HOG features are computed from: the ink connected to the head, tight box, head at the bottom, rescaled to fill the canvas | MUSCIMA++ + HOMUS (same as the SVM) |
| **context** | 32x96 | all ink in a fixed 3 x 9 staff-space window around the head, head at the bottom, fixed scale (~10.7 px per staff space) | MUSCIMA++ only - HOMUS has no staff, so the scale is undefined |

The context crop was added because beamed-note duration was the main weakness: the baseline crop
cuts a beam at the edge of a tight box and rescales every symbol to the same size, so beam
count and thickness are not comparable between symbols.

## Model

`sheet2sound/cnn.py`: 3 blocks of (conv3x3-BN-ReLU) x 2 + max-pool with 32/64/128 channels,
global average pooling, dropout 0.3, linear layer. 288 k parameters, 1.1 MB checkpoint. The
checkpoint stores the class list, crop mode and input shape; loading refuses a checkpoint whose
class order differs from `config.CLASSES`.

Training (`scripts/train_cnn.py`): AdamW (lr 1e-3, weight decay 1e-4), cosine schedule, batch
256, at most 12 epochs, early stopping on validation macro-F1 (patience 4), class-weighted
cross-entropy with the same "balanced" weights the SVM uses. Augmentation, training only: small
rotation (+-4 deg), scale (0.92-1.08) and shift (+-5 %). No flips (they change flag direction).
Stroke dilation/erosion was tried and removed: at 32x64 a 3x3 dilation fills hollow half-note
heads, turning half notes into quarters (see DEVLOG.md, run 1).

Data splits (`results/cnn/splits.json`) are writer-disjoint: MUSCIMA++ test = the official
writer-independent writers (12, 13, 15, 28, 30, 31, 39); validation = 6 further MUSCIMA++ writers
and 10 HOMUS writers; the rest is training. Only clean CVC-MUSCIMA/MUSCIMA++ pages are used for
the classifier, so no distorted variant of a test page can appear in training.

## Commands

```bash
# 1. data (see scripts/fetch_data.sh), then build crops + HOG of the same crops (~5 min)
.venv/Scripts/python.exe scripts/build_crop_dataset.py
# 2. train (CPU: ~2-5 min per epoch on a laptop; a CUDA GPU is used automatically if present)
.venv/Scripts/python.exe scripts/train_cnn.py --mode baseline --thick-p 0 --epochs 12 --patience 4
.venv/Scripts/python.exe scripts/train_cnn.py --mode context  --thick-p 0 --epochs 12 --patience 4
# 3. evaluate on identical held-out crops, then full pages
.venv/Scripts/python.exe scripts/eval_classifiers.py
.venv/Scripts/python.exe scripts/eval_muscima.py --classifier cnn
.venv/Scripts/python.exe scripts/eval_muscima.py --classifier cnn_context
# 4. tests
.venv/Scripts/python.exe -m pytest -q tests
# 5. app: choose "Deep learning (CNN)" under "Symbol classifier"
.venv/Scripts/python.exe app.py
```

Requirements: `torch` (CPU build is enough: `pip install torch --index-url
https://download.pytorch.org/whl/cpu`). Training used 14 threads of an Intel Core Ultra 5 125H
with 16 GB RAM, no GPU. If no CNN checkpoint exists, the app and `load_classifier()` fall back to
HOG + SVM and say so.

## Limitations and known failure cases

- **Rejection is weaker than the SVM's.** Both CNNs reject the *other* class less often (recall
  0.74 / 0.77 vs 0.84 on MUSCIMA++ crops), so some non-symbols are accepted as notes, rests or
  clefs: notehead precision on full pages drops slightly (0.711 -> 0.695 for the context CNN) and
  rare-class precision is low (e.g. C clef 0.48). Class weights or a rejection threshold tuned on
  validation data are the obvious next step.
- **The context CNN only knows handwritten MUSCIMA++ scans.** HOMUS cannot provide context crops,
  so it is trained on 37 MUSCIMA++ writers only. It recognised the printed and simulated-photo demo
  melodies correctly, but printed music and phone photos were not evaluated quantitatively.
- **The baseline CNN is not better overall.** It improves note durations (0.685 -> 0.723) but loses
  on macro-F1 and end-to-end error; the gain comes from the context crop, not from "deep learning"
  alone.
- **Pitch and staff detection are unchanged**, so pitch errors and the curved-staff failure of the
  classical pipeline remain. End-to-end figures still include piano/ensemble pages read by a
  monophonic reader.
- **Same test pages as before.** One test-writer page (W-12) was viewed while developing the
  original pipeline; results without W-12 are given and tell the same story. A truly untouched
  set would need new annotated pages: all 50 CVC-MUSCIMA writers already appear in MUSCIMA++, so a
  fresh writer-disjoint set means annotating new handwriting (e.g. 10-20 pages from new writers)
  or adding another annotated handwritten corpus.
- **Single training run per model**, one seed; no variance across seeds was measured.
- **Timing is laptop wall-clock.** Per-crop CPU time (14 threads): SVM path ~40 ms, CNN 6-9 ms
  (13-15 ms single-threaded); see CNN_RESULTS.md §3.
