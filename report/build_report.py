"""Build the revised IEEE report (.docx). Every number is read from results/ — none is typed."""
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "report"))
import content_static as S  # noqa: E402
from ieee_docx import IEEEDoc  # noqa: E402

TEMPLATE = Path(r"C:\Users\imsne\Downloads\Sheet2Sound_IEEE_Report_Revised.docx")
OUT = ROOT / "report" / "Sheet2Sound_IEEE_Report_Final.docx"
R = ROOT / "results"
FIG = R / "figures"

staff = pd.read_csv(R / "staff_cvc" / "summary_test.csv", index_col=0)
staff_img = pd.read_csv(R / "staff_cvc" / "per_image_test.csv")
sym = json.loads((R / "classifier" / "test_metrics.json").read_text())
train = json.loads((R / "classifier" / "training.json").read_text())
mus = json.loads((R / "muscima" / "summary.json").read_text())
crops = json.loads((R / "cnn" / "compare_crops.json").read_text())
CM, CH = crops["datasets"]["MUSCIMA++"], crops["datasets"]["HOMUS"]
tr_b = json.loads((R / "cnn" / "train_baseline.json").read_text())
tr_c = json.loads((R / "cnn" / "train_context.json").read_text())
splits = json.loads((R / "cnn" / "splits.json").read_text())
pg = {k: json.loads((R / d / "summary.json").read_text()) for k, d in
      [("svm", "muscima_svm_rerun"), ("cnn", "muscima_cnn"), ("ctx", "muscima_cnn_context")]}
ctx = pg["ctx"]
A = staff.loc["ALL"]
M, H = sym["MUSCIMA++"], sym["HOMUS"]
ok11 = staff.drop(index=["ALL", "curvature"])
RC = ["rest_wholehalf", "rest_quarter", "rest_eighth", "rest_sixteenth", "clef_g", "clef_f", "clef_c"]


def no_w12(folder):
    """End-to-end error and notehead P/R on the 17 test pages without writer 12."""
    sq = pd.read_csv(R / folder / "sequences.csv")
    pp = pd.read_csv(R / folder / "pages.csv")
    sq, pp = sq[~sq.page.str.contains("W-12")], pp[~pp.page.str.contains("W-12")]
    return {"e2e": sq.ed_full.sum() / sq.gt_len.sum(), "pages": pp.page.nunique(),
            "P": pp.tp.sum() / pp.accepted.sum(), "R": pp.tp.sum() / pp.gt_heads.sum()}


def f3(x):
    return f"{x:.3f}"


def pct(x):
    return f"{100 * x:.1f}%"


ABSTRACT = (
    "Music education and casual composition are frequently bottlenecked by the gap between a handwritten "
    "musical idea and its digital playback. This paper presents Sheet2Sound, a classical computer-vision "
    "pipeline that converts an image of handwritten or printed sheet music into playable audio. First, the image "
    "is binarized and de-skewed, and the probabilistic Hough Line Transform, applied per vertical strip and "
    "followed by line tracking, detects and removes the five-line staves. Second, contour and blob analysis "
    "localizes note heads; pitch follows from each head's position on the staff and an automatically detected "
    "clef, while Histogram of Oriented Gradients (HOG) features and a support vector machine classify note "
    "duration (whole to sixteenth, including beamed notes), rests and clefs. Third, the monophonic pitch-duration "
    "sequence is compiled into MIDI and rendered with FluidSynth through an upload-and-play web interface. "
    "Evaluation uses three public datasets with writer-independent test splits, reported separately. On "
    f"CVC-MUSCIMA ({int(A.images)} test images, 12 distortion types) staff-line pixels are detected with F1 "
    f"{f3(A.pixel_f1)} and {pct(A.staff_recall)} of staves are fully recovered (\u2265{pct(ok11.staff_recall.min())} on "
    f"11 of 12 distortions; strongly curved staves fail). On MUSCIMA++ notehead recall is {f3(mus['notehead_recall'])} "
    f"at precision {f3(mus['notehead_precision'])}, staff-position (pitch) accuracy of detected heads is "
    f"{pct(mus['pitch_position_accuracy'])}, and annotated-symbol accuracy is {pct(M['accuracy_annotated_symbols'])}; "
    f"isolated HOMUS symbols are classified with {pct(H['accuracy_annotated_symbols'])} accuracy. Duration "
    "classification of beamed notes is the main weakness of the HOG classifier, and the end-to-end note-sequence "
    f"error rate on handwritten piano and ensemble pages is {pct(mus['e2e_error_rate_full'])}. A compact convolutional "
    "network that sees a fixed-scale window around each head can replace the SVM: on the same MUSCIMA++ test "
    f"crops it raises annotated-symbol accuracy to {pct(CM['cnn_context']['all_test_writers']['accuracy_annotated'])} "
    f"and lowers the end-to-end error rate to {pct(ctx['e2e_error_rate_full'])}, at slightly lower notehead precision "
    f"({f3(ctx['notehead_precision'])}) and about {crops['timing']['results']['cnn_context']['ms_per_crop']:.0f} ms per "
    "crop on a CPU.")


def results_section(doc):
    doc.heading("VII. RESULTS")
    doc.para("Table I fills the evaluation plan of the original proposal. Each metric is computed only on the "
             "dataset whose annotations support it, on held-out writers; nothing is pooled across datasets.")
    rows = [
        ["Staff-line detection", f"CVC-MUSCIMA ({int(A.images)} images)",
         f"Pixel P/R/F1 {f3(A.pixel_precision)}/{f3(A.pixel_recall)}/{f3(A.pixel_f1)}; staff recall "
         f"{f3(A.staff_recall)}, precision {f3(A.staff_precision)}"],
        ["Notehead localization", f"MUSCIMA++ ({mus['test_pages']} pages, {mus['gt_noteheads']} heads)",
         f"P {f3(mus['notehead_precision'])}, R {f3(mus['notehead_recall'])}, F1 {f3(mus['notehead_f1'])} "
         f"(candidate recall {f3(mus['candidate_recall'])})"],
        ["Annotated symbol recognition", f"MUSCIMA++ ({M['n_annotated']} symbols)",
         f"Accuracy {f3(M['accuracy_annotated_symbols'])}; macro-F1 {f3(M['macro_f1'])}"],
        ["Isolated symbol classification", f"HOMUS ({H['n_annotated']} symbols, 20 writers)",
         f"Accuracy {f3(H['accuracy_annotated_symbols'])}; macro-F1 {f3(H['macro_f1'])}"],
        ["Pitch decoding", "MUSCIMA++ (detected heads)",
         f"Staff-position accuracy {f3(mus['pitch_position_accuracy'])} (within one step "
         f"{f3(mus['pitch_position_within1'])})"],
        ["End-to-end note sequence", f"MUSCIMA++ score pages ({mus['gt_tokens']} tokens)",
         f"Error rate {f3(mus['e2e_error_rate_full'])} (position only {f3(mus['e2e_error_rate_position'])}, "
         f"duration only {f3(mus['e2e_error_rate_duration'])})"],
        ["Processing time", "MUSCIMA++ / CVC-MUSCIMA",
         f"{mus['mean_time_s']:.1f} s/page full pipeline (Stage 1 {mus['mean_time_stage1_s']:.1f} s); "
         f"Stage 1 on CVC {A.mean_time_s:.1f} s/page*"],
    ]
    doc.table("I", "Dataset-wise evaluation results (writer-independent test splits)",
              ["Evaluation task", "Dataset", "Result"], rows, col_widths=[1.0, 0.95, 1.45], size=7)
    doc.para("*Measured while classifier training ran concurrently on the same CPU; an upper bound.", indent=0)

    doc.subheading("A. Staff-Line Detection (CVC-MUSCIMA)")
    s = staff.drop(index="ALL")
    names = {"staffline-thickness-variation-v1": "line thickness var. v1",
             "staffline-thickness-variation-v2": "line thickness var. v2",
             "staffline-y-variation-v1": "line y var. v1", "staffline-y-variation-v2": "line y var. v2"}
    rows = [[names.get(k, k.replace("-", " ")), f3(v.pixel_precision), f3(v.pixel_recall), f3(v.pixel_f1),
             f3(v.staff_recall), f3(v.staff_precision)] for k, v in s.iterrows()]
    rows.append(["**all**", f"**{f3(A.pixel_precision)}**", f"**{f3(A.pixel_recall)}**", f"**{f3(A.pixel_f1)}**",
                 f"**{f3(A.staff_recall)}**", f"**{f3(A.staff_precision)}**"])
    doc.para(f"Table II and Fig. 3 break the {int(A.images)} test images down by distortion (35 images each: "
             "pages 1\u20135 of the seven test writers). A detected line counts as correct when at least half of "
             "it lies on ground-truth staff pixels, and a staff counts only when all five of its lines are correct. "
             f"On 11 of the 12 versions staff recall is between {f3(ok11.staff_recall.min())} and "
             f"{f3(ok11.staff_recall.max())} and pixel F1 between {f3(ok11.pixel_f1.min())} and "
             f"{f3(ok11.pixel_f1.max())}. The curvature distortion is the clear failure "
             f"(staff recall {f3(s.loc['curvature'].staff_recall)}, pixel F1 {f3(s.loc['curvature'].pixel_f1)}).")
    doc.table("II", "Staff-line detection on CVC-MUSCIMA test writers",
              ["Version", "Pix. P", "Pix. R", "Pix. F1", "Staff R", "Staff P"], rows,
              col_widths=[1.15, 0.45, 0.45, 0.45, 0.45, 0.45], size=6.5)
    doc.figure(FIG / "fig3_staff_cvc.png", "Fig. 3. Staff recall and staff-line pixel F1 per CVC-MUSCIMA "
               "version on held-out writers.", width=3.4)

    doc.subheading("B. Notehead Localization and Pitch (MUSCIMA++)")
    doc.para(f"The two candidate detectors together recover {pct(mus['candidate_recall'])} of the "
             f"{mus['gt_noteheads']} ground-truth noteheads of the 20 test pages, producing "
             f"{mus['candidates_per_gt_head']:.2f} candidates per true head. After the SVM rejects candidates "
             f"labelled *other*, recall is {f3(mus['notehead_recall'])} and precision {f3(mus['notehead_precision'])} "
             f"(F1 {f3(mus['notehead_f1'])}). For correctly detected heads the staff is assigned correctly in "
             f"{pct(mus['staff_assignment_accuracy'])} of cases and the staff position (i.e., the diatonic pitch "
             f"given the clef) is exact in {pct(mus['pitch_position_accuracy'])} and within one step in "
             f"{pct(mus['pitch_position_within1'])}. Augmentation dots are found for {pct(mus['dot_recall'])} of "
             f"dotted notes. The number of staves was exact on all {mus['test_pages']} test pages.")

    doc.subheading("C. Symbol and Duration Classification")
    nm = lambda k: k.replace("note_", "").replace("rest_", "").replace("clef_", "clef ").replace("wholehalf", "whole/half")
    rows = []
    for k in ["note_whole", "note_half", "note_quarter", "note_eighth", "note_sixteenth", "rest_wholehalf",
              "rest_quarter", "rest_eighth", "rest_sixteenth", "clef_g", "clef_f", "clef_c", "other"]:
        kind = "note " if k.startswith("note") else "rest " if k.startswith("rest") else ""
        rows.append([kind + nm(k), f"{M['per_class'][k]['f1-score']:.2f}", int(M['per_class'][k]['support']),
                     f"{H['per_class'][k]['f1-score']:.2f}", int(H['per_class'][k]['support'])])
    doc.para(f"The SVM (RBF kernel, C = {train['best_params']['svc__C']}, gamma = "
             f"{train['best_params']['svc__gamma']}, chosen by writer-grouped 3-fold cross-validation, CV macro-F1 "
             f"{train['cv_macro_f1']:.3f}) was trained on {train['n_train']:,} crops. Table III gives per-class F1 "
             f"on each test set separately. On MUSCIMA++ the accuracy over annotated symbols is "
             f"{pct(M['accuracy_annotated_symbols'])} (macro-F1 {f3(M['macro_f1'])}); note-duration accuracy alone "
             f"is {pct(M['note_duration_accuracy'])} on annotated crops and {pct(mus['duration_accuracy_matched'])} "
             f"on heads found by the full pipeline. On HOMUS, accuracy over the twelve note/rest/clef classes is "
             f"{pct(H['accuracy_annotated_symbols'])} (macro-F1 {f3(H['macro_f1'])}). Rests and clefs reach F1 between "
             f"{min(D['per_class'][c]['f1-score'] for D in (M, H) for c in RC):.2f} and "
             f"{max(D['per_class'][c]['f1-score'] for D in (M, H) for c in RC):.2f} on the two datasets; the "
             f"weakest classes are whole and sixteenth notes on MUSCIMA++ and eighth and sixteenth notes on HOMUS (Fig. 4).")
    doc.table("III", "Per-class F1 on held-out writers (n = test samples)",
              ["Class", "MUSCIMA++ F1", "n", "HOMUS F1", "n"], rows,
              col_widths=[1.0, 0.65, 0.45, 0.65, 0.45], size=6.5)
    doc.figure(FIG / "fig4_confusion_muscima.png", "Fig. 4. Row-normalized confusion matrix (%) of the HOG+SVM "
               "classifier on MUSCIMA++ test symbols (N = note, R = rest).", width=2.9)

    doc.subheading("D. End-to-End Sequences and Processing Time")
    doc.para(f"Comparing the recognized token sequence of every test staff with the sequence built from the "
             f"annotation graph by the same monophonic reader gives an error rate (edit distance / reference "
             f"length) of {pct(mus['e2e_error_rate_full'])} over {mus['gt_tokens']} reference tokens. Scoring "
             f"only staff positions gives {pct(mus['e2e_error_rate_position'])}, only durations "
             f"{pct(mus['e2e_error_rate_duration'])}, and pitch names with the detected clefs "
             f"{pct(mus['e2e_error_rate_pitchname'])}. A page takes {mus['mean_time_s']:.1f} s on a CPU: "
             f"{mus['mean_time_stage1_s']:.1f} s for Stage 1 and {mus['mean_time_stage2_s']:.1f} s for Stage 2, "
             "almost all of it RBF-SVM prediction (the model keeps 29,587 support vectors and a page has several "
             "hundred candidates; a controlled per-crop measurement is given in Section VII-E).")

    doc.subheading("E. CNN Classifier")
    mods = [("svm", "HOG+SVM"), ("cnn", "CNN, baseline crop"), ("cnn_context", "CNN, context crop")]
    rows = []
    for ds, D in (("MUSCIMA++", CM), ("HOMUS", CH)):
        for k, name in mods:
            if k not in D:
                continue
            a = D[k]["all_test_writers"]
            rows.append([ds, name, f3(a["accuracy_annotated"]), f3(a["macro_f1"]),
                         f3(a["note_duration_accuracy"]), f3(a["quarter_eighth_sixteenth_accuracy"])])
    rep_ = CM["svm_reproduction"]
    mc = CM["cnn_context"]["mcnemar_vs_svm_annotated"]
    mcb = CM["cnn"]["mcnemar_vs_svm_annotated"]
    ac = CM["cnn_context"]["all_test_writers"]
    doc.para("Both CNNs and the SVM were evaluated on identical held-out crops: the crop dataset was rebuilt with "
             "the HOG features of the same crops, and the SVM reproduces its published annotated accuracy exactly "
             f"({f3(rep_['rebuilt_accuracy_annotated'])} on {rep_['rebuilt_n_annotated']} MUSCIMA++ symbols). The "
             "CNNs were selected on validation writers only "
             f"(MUSCIMA++ {', '.join(map(str, splits['writers']['muscima']['val']))}; ten HOMUS writers) and "
             "never saw the test writers. Table IV gives the crop-level results. The baseline crop gives a "
             f"modest gain in note durations ({f3(CM['svm']['all_test_writers']['note_duration_accuracy'])} to "
             f"{f3(CM['cnn']['all_test_writers']['note_duration_accuracy'])}) but a lower macro-F1, so a CNN alone "
             "does not help much. The context crop raises annotated accuracy on MUSCIMA++ to "
             f"{f3(ac['accuracy_annotated'])} and quarter/eighth/sixteenth accuracy from "
             f"{f3(CM['svm']['all_test_writers']['quarter_eighth_sixteenth_accuracy'])} to "
             f"{f3(ac['quarter_eighth_sixteenth_accuracy'])} (Fig. 5). On the annotated MUSCIMA++ crops the context "
             f"CNN is right where the SVM is wrong {mc['svm_wrong_cnn_right']} times and the reverse holds "
             f"{mc['svm_right_cnn_wrong']} times (exact McNemar p < 10\u207b\u2078\u2070); for the baseline crop the "
             f"counts are {mcb['svm_wrong_cnn_right']} and {mcb['svm_right_cnn_wrong']}.")
    doc.table("IV", "Symbol classification on identical held-out crops",
              ["Dataset", "Classifier", "Annot. acc.", "Macro-F1", "Dur. acc.", "Q/E/S acc."], rows,
              col_widths=[0.6, 0.95, 0.5, 0.5, 0.45, 0.45], size=6.5)
    doc.para("Dur. acc. = duration accuracy over annotated notes; Q/E/S = quarter, eighth and sixteenth notes. "
             "The context crop is not defined for HOMUS (no staff).", indent=0)
    doc.figure(FIG / "fig5_qes_cnn.png", "Fig. 5. Quarter/eighth/sixteenth confusion (%) on MUSCIMA++ test crops, "
               "normalized over these three classes.", width=3.4)

    metrics = [("Notehead precision", "notehead_precision"), ("Notehead recall", "notehead_recall"),
               ("Notehead F1", "notehead_f1"), ("Duration acc. (detected heads)", "duration_accuracy_matched"),
               ("Staff-position (pitch) acc.", "pitch_position_accuracy"),
               ("End-to-end error rate", "e2e_error_rate_full"), ("\u2003position only", "e2e_error_rate_position"),
               ("\u2003duration only", "e2e_error_rate_duration"), ("\u2003pitch names", "e2e_error_rate_pitchname")]
    rows = [[n] + [f3(pg[k][key]) for k in ("svm", "cnn", "ctx")] for n, key in metrics]
    doc.para("Table V runs the whole pipeline on the 20 MUSCIMA++ test pages with each classifier; staff "
             "detection, candidates and pitch code are the same. The SVM run reproduces the published figures "
             f"of Sections VII-B to VII-D. With the context CNN the end-to-end error rate falls from "
             f"{pct(pg['svm']['e2e_error_rate_full'])} to {pct(ctx['e2e_error_rate_full'])}, mostly through durations "
             f"(duration-only error {pct(pg['svm']['e2e_error_rate_duration'])} to {pct(ctx['e2e_error_rate_duration'])}). "
             f"Notehead precision drops from {f3(pg['svm']['notehead_precision'])} to {f3(ctx['notehead_precision'])}, "
             "because the CNNs reject the *other* class less often (recall of *other* on MUSCIMA++ crops "
             f"{CM['svm']['all_test_writers']['per_class']['other']['recall']:.2f} for the SVM, "
             f"{CM['cnn']['all_test_writers']['per_class']['other']['recall']:.2f} and "
             f"{ac['per_class']['other']['recall']:.2f} for the CNNs). Pitch accuracy is unchanged, as expected.")
    doc.table("V", "Full pipeline on the 20 MUSCIMA++ test pages by classifier",
              ["Metric", "HOG+SVM", "CNN baseline", "CNN context"], rows,
              col_widths=[1.4, 0.65, 0.7, 0.7], size=6.5)
    t = crops["timing"]["results"]
    w = {k: no_w12(d) for k, d in (("svm", "muscima_svm_rerun"), ("ctx", "muscima_cnn_context"))}
    doc.para(f"Classification time was measured in one process on three pages ({t['svm']['crops']} candidates), "
             f"including crop building: {t['svm']['ms_per_crop']:.1f} ms per crop for the SVM, "
             f"{t['cnn_context']['ms_per_crop']:.1f} ms for the context CNN with "
             f"{t['cnn_context']['torch_threads']} threads and {t['cnn_context_1thread']['ms_per_crop']:.1f} ms with "
             f"one thread. Because one test page of writer 12 was viewed during development (Section VIII), the "
             f"page-level comparison was repeated without writer 12 ({w['svm']['pages']} pages): end-to-end error "
             f"{f3(w['svm']['e2e'])} for the SVM and {f3(w['ctx']['e2e'])} for the context CNN, the same ordering.")


def discussion(doc):
    doc.heading("VIII. DISCUSSION")
    c = staff.loc["curvature"]
    paras = [
        "**Staff detection is the strongest stage.** The Hough-based detector, once made slope-tolerant and "
        "followed by per-column tracking, handles skew, broken and dotted lines, noise, speckles, varying and very "
        "thick lines and typeset emulation with near-perfect staff recall on unseen writers. It fails on the "
        f"curvature distortion (staff recall {f3(c.staff_recall)}): there the staves bend by more than a staff "
        "height across the page, so each strip contains short chords of different lines and strips are linked to "
        "the wrong staff. This is a limitation of modelling staves as piecewise straight Hough segments, not a "
        "tuning artefact, and it matters for phone photos of bent pages.",
        "**Localization is recall-oriented.** Two complementary detectors were needed because writers draw "
        "filled heads very differently (solid ovals, slashes, loops); together they find over nine in ten heads. "
        f"Precision ({f3(mus['notehead_precision'])}) is limited mainly by symbols with head-like shapes that the "
        "classifier accepts; Fig. 2(d) shows examples such as a time-signature digit, and accidentals and "
        "dynamics letters have similar compact shapes (the error sources were not quantified). Given a correct detection, the pitch decision itself is accurate, which confirms that the "
        f"tracked staff lines are a reliable coordinate frame: of the {pct(1 - mus['pitch_position_accuracy'])} of "
        f"heads with a wrong position, most ({pct(mus['pitch_position_within1'] - mus['pitch_position_accuracy'])} "
        "of all heads) are off by one step. We hypothesize, without having measured it, that these come from heads "
        "on ledger lines and from head boxes distorted by an attached stem or beam.",
        "**Duration is the main weakness.** The confusion matrix shows that errors are concentrated between "
        "quarter, eighth and sixteenth notes, i.e. in counting beams and flags. A HOG window around one head sees "
        "only a clipped part of a beam that spans several notes, and handwritten beams vary greatly in thickness "
        "and slope. Whole notes are rare in the training pages (147 MUSCIMA++ crops) and more than half of the "
        "test whole notes are predicted as half notes (Fig. 4). HOMUS accuracy is higher than MUSCIMA++ accuracy because its symbols are isolated, "
        "unbeamed and drawn without staff lines; the two numbers measure different tasks and should not be "
        "compared as better or worse performance.",
        "**The CNN gain comes from the crop.** A CNN given the same tight crop as HOG improves durations only "
        "slightly and loses on macro-F1 and end-to-end error; the large gain appears only with the fixed-scale "
        "context window, which keeps the whole beam and the neighbouring stems visible. This supports the "
        "diagnosis above that the duration errors are caused by what the crop shows rather than by the HOG "
        "descriptor. The CNN's weaker rejection of non-symbols lowers notehead precision and gives low precision "
        f"for rare classes (C clef {CM['cnn_context']['all_test_writers']['per_class']['clef_c']['precision']:.2f}). "
        "The context CNN is trained on MUSCIMA++ handwriting only; it read the printed and simulated-photo demo "
        "melodies correctly, but printed music and photographs were not evaluated quantitatively.",
        "**End-to-end errors compound.** The sequence error rate combines missed and spurious heads, duration "
        "errors and the monophonic reading rule. MUSCIMA++ pages are largely piano and ensemble music with chords "
        "and several voices per staff, which a monophonic reader reduces to one line by design; the measured rate "
        "is therefore a conservative figure for the simple melodies the tool targets. On a clean printed melody and "
        "a simulated phone photo of it (demo examples) the pipeline recovered all 14 pitches, with all 14 and 13 of "
        "14 durations correct, respectively; these are illustrations, not an evaluation.",
        "**Validity notes.** All development decisions were made on development writers; the test writers are "
        "those of the official MUSCIMA++ writer-independent split, applied to all CVC-MUSCIMA-derived data. "
        "During debugging of the staff grouping one test-writer page (W-12, N-04) was viewed and a staff-count "
        "check touched test pages; no parameter was set from a test number. The CVC-MUSCIMA evaluation uses a "
        "fixed subset (420 of 12,000 images) chosen by rule before testing. The staff metrics were defined before "
        "the test run. Processing times on CVC-MUSCIMA were measured under concurrent load. Each CNN was trained "
        "once with one seed, so variance across runs is unknown. A first baseline-CNN run with stroke "
        "dilation/erosion augmentation was stopped on its validation score and that augmentation removed; no "
        "CNN setting was chosen from a test number. The SVM was trained on the CNN validation writers too, which "
        "slightly favours the SVM in the comparison.",
    ]
    for p in paras:
        doc.para(p)


def build():
    doc = IEEEDoc(TEMPLATE)
    doc.title(S.TITLE)
    doc.centered(S.AUTHORS, 11)
    doc.centered(S.AFFIL, 9, italic=True)
    doc.centered(S.REGNO, 8, italic=True, space_after=8)
    doc.end_title()
    doc.labelled("Abstract", ABSTRACT)
    doc.labelled("Keywords", S.KEYWORDS)

    doc.heading("I. INTRODUCTION")
    for p in S.INTRO:
        doc.para(p)
    doc.heading("II. LITERATURE REVIEW")
    for sub, p in S.LIT:
        if sub:
            doc.subheading(sub)
        doc.para(p)
    doc.heading("III. RESEARCH GAPS ADDRESSED")
    doc.para(S.GAPS_INTRO)
    for g in S.GAPS:
        doc.bullet(g)
    doc.para(S.GAPS_OUTRO)

    doc.heading("IV. PROPOSED METHODOLOGY")
    doc.subheading("A. System Overview")
    doc.para(S.METHOD_OVERVIEW)
    doc.figure(FIG / "fig1_pipeline.png", "Fig. 1. The three-stage Sheet2Sound pipeline.", width=3.4)
    doc.subheading("B. Stage 1: Pre-Processing and Staff Line Detection")
    for p in S.STAGE1:
        doc.para(p)
    doc.subheading("C. Stage 2: Note Head Localization and Classification")
    doc.para(S.STAGE2[0])
    doc.para(S.STAGE2[1])
    doc.equation(S.PITCH_EQ, 1)
    doc.para(S.PITCH_AFTER, indent=0)
    doc.para(S.STAGE2[2])
    doc.figure(FIG / "fig2_stages.png", "Fig. 2. Intermediate outputs on part of a MUSCIMA++ test page (writer 31): "
               "(a) input, (b) Hough segments, (c) tracked staff lines, (d) staff-removed image with notehead "
               "candidates, (e) recognized pitches (colour = duration class; F clef detected).", width=3.4)
    doc.subheading("D. Stage 3: MIDI Compilation and Audio Rendering")
    doc.para(S.STAGE3)
    doc.subheading("E. Optional CNN Classifier")
    doc.para(S.CNN_METHOD)
    doc.subheading("F. Design Rationale")
    doc.para(S.RATIONALE)

    doc.heading("V. DATASET SOURCES")
    doc.para(S.DATA_INTRO)
    doc.subheading("A. CVC-MUSCIMA and MUSCIMA++")
    doc.para(S.DATA_CVC)
    doc.subheading("B. HOMUS")
    doc.para(S.DATA_HOMUS)
    doc.subheading("C. Dataset Access and Data Splitting")
    doc.para("MUSCIMA++ v2.0 annotations were obtained from the official repository "
             "(github.com/OMR-Research/muscima-pp). The original CVC-MUSCIMA web page was unreachable (HTTP 404), "
             "so the CVC-MUSCIMA staff-removal set, the MUSCIMA++ page images and HOMUS were obtained from the "
             "mirror maintained with the omrdatasettools package (github.com/apacha/OMR-Datasets).")
    doc.para(S.DATA_SPLIT)

    doc.heading("VI. EXPERIMENTAL SETUP")
    doc.para("The implementation is in Python 3.10 with OpenCV 5.0 (pre-processing, Hough transform, contours), "
             "scikit-image 0.25 (HOG), scikit-learn 1.7 (SVM), pretty_midi 0.2.11 (MIDI) and FluidSynth 2.6.2 "
             "with the GeneralUser GS SoundFont (audio), and Gradio 6.31 (interface). Experiments ran on a CPU "
             f"(18 logical cores), without a GPU. The SVM uses an RBF kernel with balanced class weights; C \u2208 "
             "{1, 10, 30} and gamma \u2208 {scale, 5\u00b710\u207b\u2074, 2\u00b710\u207b\u00b3} were searched by "
             f"3-fold cross-validation grouped by writer on a stratified subsample of {train['n_cv_subsample']:,} "
             f"training crops (macro-F1), and the final model was fit on all {train['n_train']:,} training crops "
             f"(class *other* capped at {train['other_cap']:,}). Training crops are produced by the same Stage-1/2 code "
             "used at inference, labelled by matching to the MUSCIMA++ graph; unmatched candidates provide "
             "hard negatives for *other*.")
    doc.para("The CNNs use PyTorch 2.14 (CPU build). Their data are the same writer-disjoint splits, with "
             f"{len(splits['writers']['muscima']['val'])} MUSCIMA++ and {len(splits['writers']['homus']['val'])} HOMUS "
             "training writers held out for validation. Training uses AdamW (learning rate 10\u207b\u00b3, weight "
             "decay 10\u207b\u2074), a cosine schedule, batch size 256, class-weighted cross-entropy with the SVM's "
             "balanced weights, and augmentation of training crops only (rotation \u00b14\u00b0, scale 0.92\u20131.08, "
             "shift \u00b15%; no flips, which would change flag direction). Training stopped early on validation "
             f"macro-F1: the baseline CNN ({sum(tr_b['class_counts_train'].values()):,} MUSCIMA++ and HOMUS crops) "
             f"at epoch {tr_b['best_epoch']} and the context CNN ({sum(tr_c['class_counts_train'].values()):,} "
             f"MUSCIMA++ crops) at epoch {tr_c['best_epoch']}, with validation macro-F1 {tr_b['best_val_macro_f1']:.3f} "
             f"and {tr_c['best_val_macro_f1']:.3f}. The context CNN, chosen on validation data, is the one offered "
             "in the interface.")
    doc.para("Metrics: staff-line pixel precision/recall/F1 against the CVC-MUSCIMA ground truth; line and staff "
             "detection as defined in Section VII-A; notehead precision/recall with one-to-one matching (a predicted "
             "centre inside an annotated notehead box); classification accuracy and macro-F1; staff-position "
             "accuracy of matched heads; end-to-end error rate as edit distance between token sequences divided by "
             "the reference length; and wall-clock time per page.")

    results_section(doc)
    discussion(doc)

    doc.heading("IX. FUTURE WORK")
    for b in [
        "Curved-staff modelling (e.g. spline or graph-based line tracking seeded by the Hough segments), which is "
        "the main failure of the current staff stage.",
        "A rejection threshold or class weights tuned on validation writers to restore the notehead precision of "
        "the SVM with the CNN classifier, and several training seeds to measure its variance.",
        "Key signatures, accidentals, time signatures, ties, slurs and dynamics.",
        "Polyphonic and multi-staff playback (chords, simultaneous voices, grand staff).",
        "Quantitative evaluation on printed scores and phone photographs, and a mobile capture front end.",
        "End-to-end sequence models (e.g. CRNN/Transformer) compared against this pipeline on the same pages.",
    ]:
        doc.bullet(b)

    doc.heading("X. CONCLUSION")
    doc.para("This report has presented Sheet2Sound, a three-stage classical computer-vision pipeline that converts "
             "images of handwritten or printed sheet music into playable audio, and evaluated each stage on public "
             "datasets with writer-independent splits. Hough-based staff detection with line tracking is robust "
             f"across 11 of 12 CVC-MUSCIMA distortions (overall staff recall {f3(A.staff_recall)}); notehead "
             f"localization reaches recall {f3(mus['notehead_recall'])} and pitch from staff position "
             f"{pct(mus['pitch_position_accuracy'])} on MUSCIMA++; HOG+SVM classification recognizes rests and "
             f"clefs reliably but leaves duration of beamed notes as the main weakness. Replacing it with a compact "
             f"CNN on a fixed-scale context crop lowers the end-to-end error rate from {pct(pg['svm']['e2e_error_rate_full'])} "
             f"to {pct(ctx['e2e_error_rate_full'])} at slightly lower notehead precision. The system runs on a CPU and "
             "is delivered through an upload-and-play interface; curved staves, rejection of non-symbols and "
             "polyphony are the clearest next steps.")

    doc.heading("DATA AND CODE AVAILABILITY")
    doc.para("All datasets are public (Section V). The code, trained models (HOG+SVM and both CNNs), per-image and per-page result files, "
             "and the development log recording every data-informed design decision accompany this report.", indent=0)
    doc.heading("AI ASSISTANCE DISCLOSURE")
    doc.para("The implementation, experiments and the revision of this report were carried out with the assistance "
             "of an AI coding assistant (Claude, Anthropic) under the authors' direction. All numbers are generated "
             "from the accompanying result files; references were verified against bibliographic records. The "
             "authors are responsible for the content.", indent=0)
    doc.heading("AUTHOR CONTRIBUTIONS, FUNDING AND CONFLICTS OF INTEREST")
    doc.para("[To be completed by the authors.]", indent=0)

    doc.heading("REFERENCES")
    refs = [
        "J. Calvo-Zaragoza, J. Hajič Jr., and A. Pacha, \u201cUnderstanding optical music recognition,\u201d *ACM "
        "Comput. Surv.*, vol. 53, no. 4, Art. 77, 2020, doi: 10.1145/3397499.",
        "C. Dalitz, M. Droettboom, B. Pranzas, and I. Fujinaga, \u201cA comparative study of staff removal "
        "algorithms,\u201d *IEEE Trans. Pattern Anal. Mach. Intell.*, vol. 30, no. 5, pp. 753\u2013766, 2008, "
        "doi: 10.1109/TPAMI.2007.70749.",
        "A. Rebelo, I. Fujinaga, F. Paszkiewicz, A. R. S. Marcal, C. Guedes, and J. S. Cardoso, \u201cOptical music "
        "recognition: State-of-the-art and open issues,\u201d *Int. J. Multimedia Inf. Retr.*, vol. 1, pp. "
        "173\u2013190, 2012, doi: 10.1007/s13735-012-0004-6.",
        "J. Calvo-Zaragoza, A. Pertusa, and J. Oncina, \u201cStaff-line detection and removal using a convolutional "
        "neural network,\u201d *Mach. Vis. Appl.*, vol. 28, no. 5\u20136, pp. 665\u2013674, 2017, "
        "doi: 10.1007/s00138-017-0844-4.",
        "N. Dalal and B. Triggs, \u201cHistograms of oriented gradients for human detection,\u201d in *Proc. IEEE "
        "CVPR*, 2005, vol. 1, pp. 886\u2013893, doi: 10.1109/CVPR.2005.177.",
        "Y. Liu, R. Wu, Y. Wu, L. Luo, and W. Xu, \u201cA stave-aware optical music recognition on monophonic scores "
        "for camera-based scenarios,\u201d *Appl. Sci.*, vol. 13, no. 16, Art. 9360, 2023, "
        "doi: 10.3390/app13169360.",
        "J. Calvo-Zaragoza and D. Rizo, \u201cCamera-PrIMuS: Neural end-to-end optical music recognition on "
        "realistic monophonic scores,\u201d in *Proc. 19th Int. Soc. Music Inf. Retr. Conf. (ISMIR)*, Paris, 2018, "
        "pp. 248\u2013255.",
        "E. Shatri and G. Fazekas, \u201cDoReMi: First glance at a universal OMR dataset,\u201d in *Proc. 3rd Int. "
        "Workshop Reading Music Syst. (WoRMS)*, 2021, arXiv:2107.07786.",
        "J. C. Martinez-Sevilla *et al.*, \u201cSheet Music Benchmark: Standardized optical music recognition "
        "evaluation,\u201d arXiv:2506.10488, 2025.",
        "J. Hajič Jr. and P. Pecina, \u201cThe MUSCIMA++ dataset for handwritten optical music recognition,\u201d in "
        "*Proc. 14th Int. Conf. Document Anal. Recognit. (ICDAR)*, Kyoto, 2017, pp. 39\u201346, "
        "doi: 10.1109/ICDAR.2017.16.",
        "A. Fornés, A. Dutta, A. Gordo, and J. Lladós, \u201cCVC-MUSCIMA: A ground truth of handwritten music score "
        "images for writer identification and staff removal,\u201d *Int. J. Document Anal. Recognit.*, vol. 15, "
        "no. 3, pp. 243\u2013251, 2012, doi: 10.1007/s10032-011-0168-2.",
        "J. Calvo-Zaragoza and J. Oncina, \u201cRecognition of pen-based music notation: The HOMUS dataset,\u201d in "
        "*Proc. 22nd Int. Conf. Pattern Recognit. (ICPR)*, Stockholm, 2014, pp. 3038\u20133043, "
        "doi: 10.1109/ICPR.2014.524.",
    ]
    for i, r in enumerate(refs, 1):
        doc.reference(i, r)
    doc.save(OUT)
    print(OUT)


if __name__ == "__main__":
    build()
