# Development log (research-integrity record)

Every design change that was informed by looking at data is recorded here, with the data it
was looked at on. Test writers = MUSCIMA++ v2 `testset-independent.txt` writers
(W-12, 13, 15, 28, 30, 31, 39), applied to all CVC-MUSCIMA-derived evaluations.

## 2026-11-03
- Dataset sources (official CVC page returns 404):
  - MUSCIMA++ v2.0 annotations: github.com/OMR-Research/muscima-pp releases v2.0 (official).
  - MUSCIMA++ page images (CVC-MUSCIMA "ideal" pages): github.com/apacha/OMR-Datasets mirror
    `CVC_MUSCIMA_PP_Annotated-Images.zip`.
  - CVC-MUSCIMA staff-removal set: apacha/OMR-Datasets mirror of `CVCMUSCIMA_SR.zip`
    (original URL http://www.cvc.uab.es/cvcmuscima/CVCMUSCIMA_SR.zip).
  - HOMUS: apacha/OMR-Datasets mirror of `HOMUS.zip` (original http://grfia.dlsi.ua.es/homus/HOMUS.zip).
- Environment: OpenCV 5.0.0 returns HoughLinesP as (N,4); code reshapes to be version-agnostic.
- Staff grouping changed from greedy top-down chaining to score-based selection of 5-line
  chains (line strength x spacing regularity), plus overlap-based de-duplication of staves.
  Motivated by visual inspection of W-01 N-10 (dev) and **W-12 N-04 (test writer)**, and by a
  staff-count sanity check over all 140 MUSCIMA++ pages (139/140 correct before the
  de-duplication fix). **Disclosure:** one test-writer page was viewed during this fix and the
  count check touched test pages; no parameter was tuned to a test-set number. From this point
  on, all tuning uses development writers only.
- Notehead candidates (dev writers W-01..08 only): elliptical-opening blobs alone gave 61% recall
  (W-02 draws filled heads as thin slashes). Added a second contour detector on the
  stem-removed image (only stem-thin pixels removed, so heads crossing a stem stay whole).
  Union recall 91.6% at 2.7 candidates per GT head. A tried horizontal closing lowered recall
  (88.4%) and was reverted. W-07 remains at 56% (slashes fused with stems/beams): accepted as a
  known limitation rather than tuned per-writer.
- CVC-MUSCIMA staff evaluation scope (user instruction, 2026-11-03: "if the full dataset is too
  big take a subgroup"): fixed-rule subset = pages p001-p005 of every held-out test writer
  (W-12,13,15,28,30,31,39) x all 12 distortions = 420 images. Chosen by rule before any test
  result was seen. MUSCIMA++ (20 test pages) and HOMUS test split are evaluated in full.
- Symbol classifier: RBF-SVM, hyperparameters by writer-grouped 3-fold CV on a stratified
  ~15k subsample of the training set; final fit on all training data with 'other' capped at 12k.
- Stage 1 revised on CVC-MUSCIMA **dev writers W-02, W-20, W-45 only** (page p004, 12 distortions):
  * horizontal-opening line candidates (fail for any slope > ~1.3 deg) replaced by thin
    vertical-run candidates + gap-bridging closing; Hough angle limit 10 -> 20 deg;
  * de-skew on an enlarged canvas with the affine kept (evaluation maps results back);
    binary inputs resized with nearest-neighbour (area interpolation thickened lines);
  * staff space = line thickness + modal white run (old estimator failed for 14-px lines);
  * strip linking by least-squares fit over 5 nearest strips; line clustering tolerance
    bounded by half the white gap; dense line tracking refinement; per-staff thickness.
  Dev result after changes: staff recall 0.94-1.00 on 11/12 distortions, pixel F1 0.88-0.96.
  **Curvature distortion remains a failure (staff recall 0)** -> reported as a limitation of
  the straight-segment Hough model, not tuned further.
- Staff evaluation metric redefined (before any test run): line correct if >=50% of it lies on
  (gap-bridged) GT staff pixels; staff correct if all 5 lines correct; GT staff count from the
  ideal version of the page. Reason: GT-line reconstruction fragmented on curved/typeset pages.
- First classifier training run aborted: its features were built with the old stage 1.
- Classifier trained (C=10, gamma=scale; writer-grouped CV macro-F1 0.783, 39,227 samples).
- CVC-MUSCIMA test run (420 images) executed while SVM training ran concurrently on 6 cores:
  reported per-page times are upper bounds under CPU contention.
- Demo-only fixes after all test runs (do not affect any dataset result, all dataset images are
  binary): display image shows dark ink on white for binary scans; adaptive-threshold window for
  photographs set to ~4 staff spaces from an Otsu pre-pass (a 15-px window hollowed filled heads
  in the synthetic photo example, turning quarters into halves).

## 2026-12-08 — CNN classifier upgrade (branch cnn-classifier)
- Crop dataset rebuilt (scripts/build_crop_dataset.py) with deterministic negative sampling
  (zlib.crc32 seed; the SVM builder used Python's per-process-randomized hash()). Test-set size
  and class counts match the published SVM test set exactly (MUSCIMA++ 7,966; HOMUS 2,560).
- Validation writers (fixed seed): MUSCIMA++ W-01, 04, 06, 14, 19, 29; HOMUS 10 writers
  (results/cnn/splits.json). The SVM was trained on these writers too; the CNN is not.
- CNN run 1 (baseline crops, stroke dilate/erode augmentation p=0.2 each): validation
  macro-F1 peaked at 0.634 (epoch 3) and plateaued; train accuracy only 0.68 at epoch 7.
  Validation diagnosis: half-note recall 0.17 (MUSCIMA++) / 0.21 (HOMUS) - a 3x3 dilation fills
  the few-pixel hollow head at 32x64, turning half notes into quarters (meaning-changing
  augmentation). Run stopped; checkpoint kept as models/cnn_baseline_run1_thick02.pt, log in
  results/cnn/run1_thick02/. Next runs: thickness augmentation off (thick_p=0), 12 epochs,
  patience 4. Decision based on validation data only; test set not loaded.
- CNN run 2 (thick_p=0, 12 epochs max, patience 4): baseline best val macro-F1 0.747 (epoch 6,
  early stop at 10); context best val macro-F1 0.803 on MUSCIMA++ (epoch 10 of 12).
- App/deep-learning default = context CNN, chosen on MUSCIMA++ validation macro-F1 (0.803 vs
  0.669 for the baseline CNN at its selected epoch) before any test number was looked at for the
  choice. Test evaluation then run once per model (scripts/eval_classifiers.py, eval_muscima.py
  --classifier ...). The SVM page-level re-run reproduced every published accuracy number exactly.
