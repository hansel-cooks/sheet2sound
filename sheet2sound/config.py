"""Shared constants: paths, symbol classes, splits."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
EXT = DATA / "ext"
MUSCIMA_DIR = EXT / "MUSCIMA-pp_v2.0" / "v2.0"
MUSCIMA_ANN = MUSCIMA_DIR / "data" / "annotations"
MUSCIMA_IMG = EXT / "CVC_MUSCIMA_PP_Annotated-Images" / "fulls"
HOMUS_DIR = EXT / "HOMUS" / "HOMUS"
CVC_SR_DIR = EXT / "CVCMUSCIMA_SR"
MODELS = ROOT / "models"
RESULTS = ROOT / "results"
TOOLS = ROOT / "tools"

SEED = 2026

# Writer-independent test writers = writers of MUSCIMA++ v2 "testset-independent.txt".
# The same writers are held out from CVC-MUSCIMA so no test writer is ever seen in development.
def muscima_test_pages():
    return [l.strip() for l in (MUSCIMA_DIR / "specifications" / "testset-independent.txt")
            .read_text().splitlines() if l.strip()]

def test_writers():
    return sorted({int(p.split("_W-")[1][:2]) for p in muscima_test_pages()})

# Unified symbol classes for the HOG + SVM classifier (SPEC.md).
NOTE_CLASSES = ["note_whole", "note_half", "note_quarter", "note_eighth", "note_sixteenth"]
REST_CLASSES = ["rest_wholehalf", "rest_quarter", "rest_eighth", "rest_sixteenth"]
CLEF_CLASSES = ["clef_g", "clef_f", "clef_c"]
OTHER = "other"
CLASSES = NOTE_CLASSES + REST_CLASSES + CLEF_CLASSES + [OTHER]

# Duration in quarter-note beats.
BEATS = {
    "note_whole": 4.0, "note_half": 2.0, "note_quarter": 1.0, "note_eighth": 0.5, "note_sixteenth": 0.25,
    "rest_whole": 4.0, "rest_half": 2.0, "rest_quarter": 1.0, "rest_eighth": 0.5, "rest_sixteenth": 0.25,
}

# Diatonic step of the bottom staff line, counted as 7*octave + letter index (C=0 ... B=6).
# Treble: bottom line E4; bass: G2; alto C clef default: F3 (C clefs are re-anchored by position).
LETTERS = "CDEFGAB"
def step_of(name):
    return 7 * int(name[1:]) + LETTERS.index(name[0])
CLEF_BOTTOM_STEP = {"clef_g": step_of("E4"), "clef_f": step_of("G2"), "clef_c": step_of("F3")}

DEFAULT_TEMPO = 100
DEFAULT_TIME_SIG = (4, 4)
