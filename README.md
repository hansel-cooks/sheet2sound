# Sheet2Sound

Classical computer-vision pipeline that turns an image of handwritten or printed sheet music
into playable audio: Hough-based staff detection → contour/blob notehead localization →
pitch from staff position + HOG/SVM duration and symbol classification → MIDI → audio.
Python only, CPU only. Design decisions: [SPEC.md](SPEC.md). Data-handling record: [DEVLOG.md](DEVLOG.md).

## Run the demo

```bash
.venv/Scripts/python.exe app.py
```

Open http://127.0.0.1:7860, upload a photo or scan (or pick an example), press
**Recognize and play**. The page shows every stage, the recognized note table, plays the
audio and offers the MIDI file. Audio uses FluidSynth + GeneralUser GS when present in
`tools/`, otherwise a pure-Python synthesizer.

## Deep-learning classifier (optional)

A compact PyTorch CNN can replace the HOG + SVM symbol classifier: choose **Deep learning (CNN)**
under *Symbol classifier* in the app. It uses a fixed-scale "context" crop that keeps whole beams
visible. On the held-out MUSCIMA++ test pages it lowers the end-to-end note-sequence error rate
from 0.546 to 0.397 and raises duration accuracy of detected heads from 0.70 to 0.90, at slightly
lower notehead precision. Details, training commands and all numbers: [docs/CNN.md](docs/CNN.md),
[docs/CNN_RESULTS.md](docs/CNN_RESULTS.md). Needs `torch` (CPU build is enough); without a CNN
checkpoint the app falls back to HOG + SVM.

## Reproduce the experiments

```bash
.venv/Scripts/python.exe scripts/build_symbol_dataset.py   # HOG features: MUSCIMA++ + HOMUS
.venv/Scripts/python.exe scripts/train_classifier.py       # RBF-SVM, writer-grouped CV
.venv/Scripts/python.exe scripts/eval_symbols.py           # MUSCIMA++ / HOMUS symbol accuracy
.venv/Scripts/python.exe scripts/eval_muscima.py           # noteheads, pitch, end-to-end
.venv/Scripts/python.exe scripts/eval_staff_cvc.py --limit 5   # CVC-MUSCIMA staff lines
```

Results are written to `results/`. Test writers (W-12, 13, 15, 28, 30, 31, 39) come from the
MUSCIMA++ v2 writer-independent split and are never used for development.

## Layout

| Path | Contents |
|---|---|
| `sheet2sound/preprocess.py` | grayscale, adaptive binarization, Hough de-skew, run-length scale |
| `sheet2sound/staff.py` | Hough staff-line detection, staff grouping, tracking, removal |
| `sheet2sound/noteheads.py` | notehead/component candidates, augmentation dots |
| `sheet2sound/features.py` | crop normalization + HOG |
| `sheet2sound/classify.py` | SVM classifier |
| `sheet2sound/sequence.py` | pitch mapping, monophonic sequencing, edit distance |
| `sheet2sound/audio.py` | MIDI compilation and audio rendering |
| `sheet2sound/pipeline.py` | end-to-end run + stage visualizations |
| `sheet2sound/datasets.py` | MUSCIMA++, HOMUS, CVC-MUSCIMA loaders |
| `app.py` | Gradio demo |
