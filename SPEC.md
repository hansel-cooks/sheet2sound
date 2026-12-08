# Sheet2Sound — Implementation Spec (agreed 2026-11-03)

Source of truth: `Sheet2Sound_IEEE_Report_Revised.docx` (Patil, Bera, Tyagi). Anything not listed
here follows the report verbatim. Language: Python only (3.10, CPU, no deep learning).

## Pipeline (report §IV)
1. **Pre-processing + staff detection** — grayscale → adaptive threshold → de-skew → Hough Line
   Transform → group into 5-line staves; staff spacing = diatonic step unit.
2. **Localization + classification** — contour/blob analysis per staff for noteheads (size/aspect
   filters); pitch from centroid offset vs staff lines; HOG over notehead+stem/flag box → **SVM**.
3. **MIDI + audio** — pretty_midi → FluidSynth + GM piano SoundFont; pure-Python numpy synth fallback.

## Agreed decisions
| Topic | Decision | Relation to report |
|---|---|---|
| Reading order | Monophonic: staves top→bottom, each left→right; stacked noteheads collapse to top note | As report |
| Clef | **Auto-detected** (G/F/C) by the HOG+SVM classifier; key signatures & accidentals ignored | **Extension** — report lists clef detection as future work; report text must be updated |
| Duration classes | whole, half, quarter, eighth, **sixteenth**, + dotted variants (dot = blob right of head) | Sixteenth added |
| Extra symbols | **Rests** (whole/half/quarter/eighth/sixteenth) and **beamed notes** (beam count = flag count) | Extension |
| Classifier | SVM only (hyperparameters by writer-grouped CV) | As report ("such as an SVM") |
| Classifier training data | **MUSCIMA++ crops + HOMUS combined** | **Change** — report keeps them separate; §V-B/§VI must be updated |
| HOMUS evaluation | Isolated-symbol accuracy on a writer-held-out HOMUS test split that is **never** in the combined training set | Keeps report's separate-evaluation rule valid |
| Tempo / metre | Assumed 4/4, 100 BPM; tempo slider in demo | As report ("assumed") |
| Demo | Gradio app: upload/photo → every stage visualised → play audio → download MIDI | As report ("minimal web interface") |
| Printed music | Demo accepts it; no quantitative printed evaluation (no printed dataset in the report) | As report |

## Datasets & splits (report §V)
- **CVC-MUSCIMA** (staff-removal set with GT) — staff-line detection: pixel-level P/R/F1 + staff-level detection rate. Official ICDAR-2013 train/test partition. Official site is 404 → use published mirrors.
- **MUSCIMA++ v2** — notehead localization P/R (IoU-matched), symbol classification accuracy, pitch = staff-position accuracy (clef-independent) plus pitch-name accuracy with GT clef, end-to-end note-sequence error rate on staves the annotations support. Writer-independent test set from the dataset's spec.
- **HOMUS** — strokes rendered to images; writer-grouped split.
- Processing time per page on CVC-MUSCIMA / MUSCIMA++.
- Per-dataset results reported separately, never pooled into one score (report §VIII).

## Research workflow
- ARS skills installed as project skills in `.claude/skills/` (deep-research, academic-paper,
  academic-paper-reviewer, academic-pipeline, sr-screener); protocols followed in this session.
- Deliverable: code + experiments + revised IEEE report (.docx): Results/Table I filled, Discussion,
  Fig. 1, methodology text updated for the changes above, reference list [1]–[10] reconstructed from
  in-text context and **verified against real sources**; unverifiable entries flagged, never guessed.
- Experiments are run by code in this repo; every reported number must trace to a results file.
