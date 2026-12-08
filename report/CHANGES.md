# What changed between the submitted report and the revised report

## Citation renumbering (IEEE: numbered in order of first appearance)

| Old | New | Work |
|---|---|---|
| [1] | [1] | Calvo-Zaragoza, Hajič, Pacha 2020 (survey) |
| [2] | [2] | Dalitz et al. 2008 (staff removal comparison) |
| [9] | [3] | Rebelo et al. 2012 (OMR survey) |
| [8] | [4] | Calvo-Zaragoza, Pertusa, Oncina 2017 (CNN staff removal) |
| [10] | [5] | Dalal & Triggs 2005 (HOG) |
| [7] | [6] | Liu et al. 2023 (stave-aware camera OMR) |
| [3] (Camera-PrIMuS) | [7] | Calvo-Zaragoza & Rizo 2018 |
| [3] (DoReMi) | [8] | Shatri & Fazekas 2021 — was a duplicate [3] |
| [4] | [9] | Sheet Music Benchmark 2025 |
| [5] | [10] | Hajič & Pecina 2017 (MUSCIMA++) |
| [6] | — | was never cited in the text |
| — | [11] | Fornés et al. 2012 (CVC-MUSCIMA) — dataset used, now cited |
| — | [12] | Calvo-Zaragoza & Oncina 2014 (HOMUS) — dataset used, now cited |

Verification evidence and open judgement calls: [references_verification.md](references_verification.md).

## Content changes (all agreed in SPEC.md)

- **Abstract / Conclusion**: results added; "to be completed after implementation" removed.
- **Contributions (I)**: clef detection, beams, rests, sixteenth notes; writer-independent evaluation.
- **Lit. review (II)**: only citation numbers changed; the "four stages" sentence now also cites Rebelo [3].
- **Methodology (IV)**: rewritten to describe what the code does (thin-run Hough candidates, strip grouping,
  line tracking, two notehead detectors, 13-class HOG+SVM, dot detection, clef-anchored pitch, sequencing).
- **Datasets (V)**: download sources (official CVC page offline; mirrors listed), verified ground-truth
  semantics, splits, **combined MUSCIMA++ + HOMUS training** (the submitted text kept them separate).
- **Experimental setup (VI)**: software versions, hardware, hyperparameter search, metric definitions,
  the 420-image CVC subset rule.
- **Results (VII)**: Table I filled; per-distortion staff table; per-dataset classification table; figures.
- **Discussion (VIII)**: written from the results, including failure cases and the disclosure that one
  test-writer page was viewed during development.
- **Future work (IX)**: clef detection removed (now implemented); key signatures/accidentals, curved staves,
  polyphony remain.
- **New end matter**: Data and code availability; AI-assistance disclosure. Author contributions, funding and
  conflict-of-interest statements are left for the authors to fill in — they cannot be stated on your behalf.

## CNN update (December 2026)

All numbers are read from `results/cnn/`, `results/muscima_svm_rerun/`, `results/muscima_cnn/` and
`results/muscima_cnn_context/` by `report/build_report.py`; see docs/CNN_RESULTS.md for the full tables.

- **Abstract / Conclusion**: one sentence each on the context CNN (end-to-end error 54.6% → 39.7%, lower
  notehead precision, ~9 ms per crop).
- **Keywords**: "Convolutional Neural Network" added. **Contributions (I)**: item (v).
- **Methodology**: new IV-E "Optional CNN Classifier" (baseline vs context crop, architecture); Design
  Rationale is now IV-F and says the CNN replaces only the classifier.
- **Experimental setup (VI)**: PyTorch, validation writers, optimizer, augmentation, early stopping.
- **Results**: new VII-E with Table IV (identical held-out crops, incl. HOMUS), Fig. 5 (quarter/eighth/
  sixteenth confusion), Table V (full pipeline per classifier), McNemar counts, controlled CPU timing, and
  the comparison without writer 12. VII-D no longer quotes the earlier "about 20 ms per crop" estimate;
  the controlled measurement in VII-E is 39.6 ms.
- **Discussion (VIII)**: "The CNN gain comes from the crop" paragraph; validity notes add single seed, the
  stopped first CNN run, and that the SVM also trained on the CNN validation writers.
- **Future work (IX)**: beam-counting and faster-classifier bullets replaced (addressed by the context CNN);
  rejection threshold, seeds, printed/photo evaluation and end-to-end models listed instead.
