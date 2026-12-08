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
