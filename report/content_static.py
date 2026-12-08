"""Report text that does not depend on experimental numbers. Citations are renumbered in
order of first appearance (mapping to the original numbers in report/CHANGES.md)."""

TITLE = "Sheet2Sound: A Computer Vision Pipeline for Converting Handwritten Musical Notation into Playable Audio"
AUTHORS = "Prathamesh Patil, Srija Bera, and Snehal Tyagi"
AFFIL = "Department of Artificial Intelligence and Machine Learning Engineering, Section AIML-A"
REGNO = "Reg. No. 240962052, 240962300, 240962368"

KEYWORDS = ("Optical Music Recognition, Computer Vision, Hough Transform, Histogram of Oriented Gradients, "
            "Staff Line Detection, Convolutional Neural Network, MIDI Synthesis, Handwritten Notation, Audio Rendering.")

INTRO = [
    "Music notation is still, for most learners and casual composers, first produced by hand: on manuscript "
    "paper, in a practice notebook, or on a whiteboard during a songwriting session. Converting that handwritten "
    "idea into something audible currently requires either re-entering it note by note into notation software "
    "such as MuseScore or Finale, or possessing enough sight-reading skill to play it back on an instrument. Both "
    "routes are slow and discourage the kind of rapid iteration that benefits music learning and composition.",
    "Sheet2Sound removes this bottleneck by treating the problem as an image-to-audio pipeline: a user "
    "photographs a page of hand-drawn or printed sheet music, and the system automatically detects the staff, "
    "localizes and classifies the notes, and renders the result as playable audio through MIDI synthesis. Unlike "
    "systems that stop at symbolic recognition (outputting MusicXML or a similar score format for further "
    "editing), Sheet2Sound is designed around the specific, narrower goal of immediate playback, which allows the "
    "pipeline to stay lightweight and avoid dependence on large deep-learning models or GPU inference.",
    "The specific contributions of this work are: (i) a classical computer-vision staff-detection and "
    "notehead-localization pipeline built around the Hough Line Transform and contour/blob analysis, extended with "
    "strip-wise grouping and line tracking so that skewed, broken and wavy staves are followed; (ii) a HOG-based "
    "classifier for note duration (whole to sixteenth, including beamed notes), rests and clefs, with automatic "
    "clef detection used for pitch mapping; (iii) integration of recognition with MIDI generation and audio "
    "playback through an upload-and-play web interface; (iv) a dataset-specific evaluation on three public "
    "datasets, CVC-MUSCIMA, MUSCIMA++ and HOMUS, using writer-independent test splits; and (v) a compact convolutional neural network (CNN) that can "
    "replace the HOG+SVM classifier, compared with it on identical held-out crops and pages.",
]

LIT = [
    ("", "Optical Music Recognition (OMR) is a long-standing sub-field of document image analysis concerned with "
         "automatically extracting musical information from images of sheet music [1]. The OMR pipeline is "
         "traditionally decomposed into four stages: image pre-processing, staff processing (detection and, "
         "optionally, removal), musical symbol recognition, and reconstruction of musical semantics [1], [3]."),
    ("A. Staff Line Detection and Removal",
     "Staff line detection establishes the coordinate system used by every later stage, since the pitch of a note "
     "is determined by its vertical position relative to the staff. Classical approaches include horizontal "
     "projection profiling, run-length and line-adjacency-graph analysis, skeletonization combined with contour "
     "tracking, and the Hough Line Transform, which accumulates votes for candidate lines in parameter space and "
     "is comparatively robust to the broken, slightly skewed lines typical of handwritten and camera-captured "
     "scores [2], [3]. More recent work has reframed staff-line detection and removal as a supervised "
     "pixel-classification task solved with convolutional neural networks, reporting improved robustness over "
     "hand-engineered transformations at the cost of requiring labelled training data [4]. Despite this progress, "
     "staff-line processing in handwritten scores remains an open problem, since handwriting introduces "
     "curvature, variable line thickness, and inconsistent spacing that printed scores do not exhibit [1]."),
    ("B. Symbol Localization and Classification",
     "Once the staff reference is established, individual symbols (principally note heads, stems, flags, and "
     "rests) must be localized and classified. Contour and blob detection are standard tools for notehead "
     "localization once the image is binarized, while shape descriptors such as the Histogram of Oriented "
     "Gradients capture the stem, flag, and fill-pattern cues needed to distinguish whole, half, quarter, and "
     "eighth notes from one another. Dalal and Triggs originally proposed HOG for pedestrian detection [5], and it "
     "has since been adopted broadly in document and symbol recognition tasks where local gradient orientation is "
     "more discriminative than raw pixel intensity. Camera-based and stave-aware extensions of this idea have also "
     "been explored for printed, camera-captured monophonic scores, improving pitch accuracy by explicitly "
     "modelling staff position during symbol classification [6]."),
    ("C. End-to-End and Deep-Learning-Based OMR",
     "A separate and increasingly dominant line of work treats OMR as an end-to-end sequence recognition problem, "
     "using convolutional-recurrent architectures trained on paired image-transcription data to output a full "
     "symbolic sequence directly, without an explicit staff-removal or symbol-segmentation stage [1], [7]. "
     "Camera-PrIMuS demonstrated this approach on monophonic, camera-captured scores with synthetic distortions "
     "[7], and more recent datasets such as DoReMi [8] and the Sheet Music Benchmark [9] extend evaluation to "
     "full-page and pianoform (polyphonic, multi-staff) recognition. These systems typically achieve strong "
     "symbol-level accuracy but require substantially larger, carefully annotated datasets and heavier compute "
     "than a classical pipeline, which is a meaningful constraint for a student or hobbyist-facing tool."),
    ("D. From Recognition to Audio",
     "Comparatively little published work carries OMR output through to immediate audio playback; most systems "
     "and datasets evaluate recognition accuracy against a symbolic ground truth (MusicXML, **kern, or a notation "
     "graph as in MUSCIMA++ [10]) rather than against an audible rendering. Where playback is offered, it is "
     "typically a downstream feature of commercial notation software rather than the object of study in the OMR "
     "literature itself. This leaves the specific combination of lightweight, handwriting-oriented recognition "
     "with direct MIDI synthesis comparatively unexplored in a single, unified pipeline."),
]

GAPS_INTRO = "Based on the literature surveyed in Section II, the following gaps motivate the design of Sheet2Sound:"
GAPS = [
    "**Handwritten-notation focus:** a large share of practical OMR research and tooling targets printed or "
    "engraved scores; handwritten notation, which is noisier and more variable, remains comparatively "
    "under-served [1], [10].",
    "**Stop-at-symbols limitation:** many systems output a symbolic representation (MusicXML, **kern, a notation "
    "graph) and treat recognition accuracy as the end goal, rather than closing the loop to audible playback "
    "[7]–[10].",
    "**Compute and data cost:** state-of-the-art end-to-end deep-learning OMR systems achieve strong accuracy but "
    "depend on large annotated datasets and non-trivial training infrastructure [7], [9], which is "
    "disproportionate for a lightweight, accessible, student-built tool.",
    "**Fragmented tooling:** staff detection, symbol classification, and audio rendering are frequently studied "
    "and evaluated as separate problems; Sheet2Sound's contribution is integrating a classical CV recognition "
    "pipeline directly with MIDI generation and playback behind a single interface.",
]
GAPS_OUTRO = ("Sheet2Sound addresses these gaps by deliberately using classical, interpretable computer-vision "
              "techniques (Hough Line Transform and HOG-based classification) rather than a deep end-to-end model, "
              "and by making audio playback, not symbolic transcription, the terminal output of the pipeline.")

METHOD_OVERVIEW = ("Sheet2Sound is organized as a three-stage pipeline (Fig. 1): (1) image pre-processing and "
                   "staff line detection, (2) note head localization, pitch mapping, and symbol/duration "
                   "classification, and (3) MIDI compilation and audio rendering through a user interface. All "
                   "stages are implemented in Python and run on a CPU; Fig. 2 shows the intermediate output of "
                   "each stage on a test page.")

STAGE1 = [
    "*Pre-processing.* The input is converted to grayscale. Already-binary scans are only polarity-normalized; "
    "photographs are smoothed (3×3 Gaussian) and binarized with a Gaussian adaptive threshold to compensate "
    "for uneven lighting; its window is set to about four staff spaces, estimated from a global Otsu pre-pass, so "
    "that it is wider than a filled note head. Two scale parameters are then estimated from "
    "vertical run lengths, as is standard in OMR [2]: the staff-line thickness *t* (the most frequent ink run) "
    "and the staff-line distance *d* (t plus the most frequent white run). Skew is estimated as the median angle "
    "of long near-horizontal probabilistic-Hough segments, and the page is rotated onto an enlarged canvas so "
    "that no corner is cropped; the affine transform is kept so that results can be mapped back to the input.",
    "*Hough staff detection.* Staff-line candidate pixels are ink pixels whose vertical run is at most about "
    "2*t*: this removes stems, filled note heads, beams and most text while keeping lines at any moderate slope. "
    "Interruptions are bridged with a horizontal closing of length *d*, and the probabilistic Hough Line "
    "Transform extracts segments with |angle| < 20°, minimum length 2*d* and maximum gap *d*/2. To follow "
    "lines that are not globally straight, the page is divided into vertical strips (width ≈ 5*d*). In each "
    "strip the segments crossing the strip centre are clustered by height, and every candidate chain of five "
    "lines with near-equal gaps (±28% of *d*, one missing line allowed) is scored by total line length "
    "times spacing regularity; the best non-overlapping chains are the staves of that strip. Staves are linked "
    "across strips by a least-squares prediction from the five nearest strips, de-duplicated, and finally "
    "refined by tracking each line column by column to the nearest thin-ink pixel within 0.2*d* (median "
    "smoothed). The vertical gap between adjacent lines gives the diatonic step used for pitch mapping.",
    "*Staff-line removal.* A pixel is labelled staff-line if it lies within half a line thickness plus 2 px of a tracked "
    "line and its vertical run is at most max(*t*+3, 1.8*t*), using a per-staff thickness estimate. Symbols that "
    "cross a line have longer runs and are preserved.",
]

STAGE2 = [
    "*Notehead localization.* Two contour/blob detectors run on the staff-removed image and their candidates are "
    "merged: (a) solid blobs that survive an elliptical opening of diameter 0.45*d* after hole filling (so hollow "
    "half and whole heads become solid), filtered by size, aspect ratio and solidity relative to *d*; and (b) "
    "notehead-sized connected components after removing stem pixels (long vertical runs that are stem-thin), "
    "which recovers heads drawn as thin slashes or open loops. Vertically merged clusters taller than 1.4*d* are "
    "split, duplicates within 0.45*d* are merged, and candidates farther than 4.5*d* from every staff are dropped.",
    "*Pitch.* For a notehead centroid (*x*, *y*) the staff position *p* is measured in half staff-spaces above the "
    "bottom line, using the tracked line curves at *x*:",
    "*Duration and symbol classification.* For each notehead candidate the ink connected to the head inside a "
    "window covering its stem and flags/beams (from 0.6*d* left to 1.3*d* right, ±4.2*d* vertically) is "
    "cropped and flipped so the head is at the bottom; isolated components near the staff (rest and clef "
    "candidates) are cropped whole. Each crop is padded to a 1:2 aspect ratio, resized to 32×64 pixels and "
    "described by HOG (9 orientations, 8×8-pixel cells, 2×2-cell blocks, L2-Hys; 756 values) plus the "
    "crop's log aspect ratio and ink density. An RBF-kernel SVM assigns one of 13 classes: whole, half, quarter, "
    "eighth and sixteenth notes (a beam counts like a flag), whole/half, quarter, eighth and sixteenth rests, "
    "G, F and C clefs, and *other*, which rejects false notehead candidates and unrelated symbols. Whole and half "
    "rests share a shape and are separated by position (hanging below or sitting on a line). Augmentation dots "
    "are found by blob analysis (a compact blob 0.12–0.6*d* wide just right of the head) and multiply the "
    "duration by 1.5.",
]
PITCH_EQ = "p = (y_bottom(x) − y) / (s(x)/2),   pitch step = b(clef) + round(p)"
PITCH_AFTER = ("where *s*(*x*) is the local staff spacing and *b* is the diatonic step of the bottom line for the "
               "active clef (E4 for G clef, G2 for F clef; a C clef marks C4 on the line through its centre, so "
               "alto and tenor clefs are both handled). The clef is the most recent clef the classifier detected "
               "on that staff (treble if none); the demo also lets the user override it. Ledger-line positions "
               "follow from the same scale. Key signatures and accidentals are not interpreted (Section IX).")

STAGE3 = ("Staves are read top to bottom and each staff left to right as one monophonic melody: notes whose "
          "centres lie within 0.6*d* of each other (chords or a second voice) collapse to the highest note, and "
          "rests that overlap a note are dropped. The resulting (pitch, duration) sequence is compiled into a "
          "single-track MIDI file with pretty_midi, with durations converted to ticks at an assumed 4/4 metre and "
          "a default tempo of 100 BPM (adjustable in the interface). The MIDI file is rendered to audio with "
          "FluidSynth and the General MIDI GeneralUser GS piano; if FluidSynth is unavailable, a pure-Python "
          "additive synthesizer renders the same MIDI. The output is exposed through a minimal web interface "
          "built with Gradio: the user uploads a photograph (or uses a webcam), sees every intermediate stage, "
          "presses play to hear the result, and can download the MIDI file.")

CNN_METHOD = (
    "As an optional alternative to HOG+SVM, a compact CNN classifies the same candidates into the same 13 "
    "classes; every other stage is unchanged and the user selects the classifier in the interface. Two input "
    "crops were compared. The *baseline crop* is exactly the 32×64 canvas the HOG features are computed from. "
    "The *context crop* takes all ink in a fixed window of 3*d* × 9*d* centred on the candidate, flips it so "
    "the head is at the bottom and resizes it to 32×96 pixels, i.e. a fixed scale of about 10.7 pixels per "
    "staff space. It was designed for the duration errors of the HOG classifier: a tight crop cuts a beam at the "
    "box edge and rescales every symbol to fill the canvas, so beam count and thickness are not comparable "
    "between symbols. The network has three blocks of two 3×3 convolution–batch-normalization–ReLU "
    "layers followed by 2×2 max pooling (32, 64 and 128 channels), global average pooling, dropout 0.3 and a "
    "linear layer (288,557 parameters, 1.1 MB). Training and inference build crops with one shared function, "
    "so the preprocessing is identical in both. The context crop needs the staff space *d* and is therefore "
    "trained on MUSCIMA++ only; HOMUS symbols have no staff.")

RATIONALE = ("The pipeline deliberately favors classical, hand-engineered computer-vision techniques over an "
             "end-to-end deep-learning model. The optional CNN (Section IV-E) replaces only the classifier and keeps the classical stages around it. This keeps the system trainable and runnable without GPU "
             "infrastructure, keeps each stage individually interpretable and debuggable (a property that is "
             "valuable when diagnosing failures on handwritten input), and reduces dependence on very large "
             "labelled datasets, which are scarce for handwritten notation specifically compared to printed "
             "scores [1], [10].")

DATA_INTRO = ("The project uses three publicly available datasets: CVC-MUSCIMA [11], MUSCIMA++ [10], and HOMUS "
              "[12]. No additional data collection was performed. Each dataset is used only for tasks supported "
              "by its annotations; in particular, isolated-symbol data is not treated as full-page score images.")

DATA_CVC = ("CVC-MUSCIMA contains 1,000 handwritten pages (50 writers × 20 pages) on printed staff paper. "
            "Its staff-removal release provides, for each page, the original image and 11 synthetic distortions "
            "(curvature, interrupted lines, Kanungo noise, rotation, two line-thickness variations, two "
            "line-height variations, thickness ratio, typeset emulation, white speckles), each with a "
            "ground-truth image containing exactly the staff-line pixels; we verified that every image equals "
            "the union of its staff-line ground truth and its symbol layer. It is used for staff-line detection "
            "and removal. MUSCIMA++ v2.0 annotates 140 CVC-MUSCIMA pages with a notation graph of symbols "
            "(noteheads, stems, beams, flags, rests, clefs, dots, staff lines, ...) and their relationships. "
            "It is used for notehead localization, symbol classification, pitch decoding and end-to-end note "
            "sequences: a notehead's duration is derived from its links to beams and flags, its staff from its "
            "staff link, and its ground-truth staff position from the annotated staff lines.")
DATA_HOMUS = ("HOMUS contains 15,200 isolated handwritten symbols (100 writers × 32 classes) recorded as pen "
              "strokes. Strokes are rendered to images with a pen width proportional to symbol size. Twelve "
              "HOMUS classes map onto our vocabulary (whole to sixteenth notes, the four rest shapes and three "
              "clefs); accidentals, time signatures, barlines and dots are used as examples of *other*; 32nd and "
              "64th notes and rests are excluded. HOMUS is not used for any staff-level or full-page claim.")
DATA_SPLIT = ("MUSCIMA++ v2.0 provides an official writer-independent test set (20 pages from writers 12, 13, 15, "
              "28, 30, 31 and 39), which we use. CVC-MUSCIMA has no official partition in the staff-removal "
              "release; to keep every test writer unseen we hold out the same seven writers. Owing to compute "
              "limits, the CVC-MUSCIMA test set is a fixed subset chosen by rule before testing: pages 1–5 "
              "of each test writer in all 12 versions (420 images). HOMUS has no official split; 20 of the 100 "
              "writers were drawn at random (fixed seed) as test writers. The symbol classifier is trained on "
              "the union of the MUSCIMA++ training pages (120 pages, 43 writers) and the 80 HOMUS training "
              "writers; neither test split is used for training or tuning. Results are reported per dataset "
              "and never pooled.")
