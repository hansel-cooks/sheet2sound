"""Sheet2Sound demo: upload a photo/scan of sheet music, see every pipeline stage, hear it.

Run:  .venv\\Scripts\\python.exe app.py   then open http://127.0.0.1:7860
"""
import tempfile
import time
from pathlib import Path

import cv2
import gradio as gr
import numpy as np
import pandas as pd

from sheet2sound import audio, config as C, pipeline as P
from sheet2sound.classify import load_classifier

CLASSIFIERS = {"Classical (HOG + SVM)": "classical", "Deep learning (CNN)": "cnn_context"}
_LOADED = {}
CLEFS = {"Auto-detect": None, "Treble (G clef)": "clef_g", "Bass (F clef)": "clef_f",
         "Alto (C clef, middle line)": "clef_c"}
OUT = Path(tempfile.gettempdir()) / "sheet2sound_demo"


def _fit(img, max_w=1600):
    h, w = img.shape[:2]
    if w > max_w:
        img = cv2.resize(img, (max_w, int(h * max_w / w)), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB) if img.ndim == 3 else img


def get_classifier(choice):
    """Load each classifier once. A missing CNN checkpoint falls back to HOG+SVM with a note."""
    name = CLASSIFIERS[choice]
    if name not in _LOADED:
        _LOADED[name] = load_classifier(name)
    return _LOADED[name]


def recognize(image, clef_choice, tempo, clf_choice="Classical (HOG + SVM)"):
    if image is None:
        raise gr.Error("Upload an image of sheet music first.")
    clf, clf_note = get_classifier(clf_choice)
    if clf_note:
        gr.Warning(clf_note)
    bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR) if image.ndim == 3 else image
    res = P.run(bgr, clf, clef_override=CLEFS[clef_choice])
    s1 = res.stage1
    if not s1["staves"]:
        raise gr.Error("No five-line staff was found. Try a sharper, straighter, well-lit photo.")

    used = "CNN" if clf.name == "cnn" else "HOG+SVM"
    gallery = [
        (_fit(s1["gray"]), f"1a. Grayscale (de-skewed by {s1['skew_deg']:.1f}°)"),
        (_fit(255 - s1["binary"]), f"1b. Adaptive binarization (line thickness {s1['line_thickness']} px, staff space {s1['staff_space']} px)"),
        (_fit(P.draw_hough(s1)), f"1c. Hough line segments ({len(s1['hough']['segments'])})"),
        (_fit(P.draw_staves(s1)), f"1d. Detected staves ({len(s1['staves'])}) after grouping + tracking"),
        (_fit(255 - s1["symbols"]), "1e. Staff lines removed"),
        (_fit(P.draw_candidates(res)), f"2a. Notehead candidates (green = accepted by the {used} classifier, grey = rejected; magenta = rests/clefs)"),
        (_fit(P.draw_recognition(res)), "2b. Recognized pitch + duration (colour = duration class)"),
    ]

    rows = []
    for si, staff_tokens in enumerate(res.tokens):
        for t in staff_tokens:
            rows.append({"staff": si + 1, "type": t["type"],
                         "pitch": t.get("name", "—"), "MIDI": t.get("midi", ""),
                         "duration": t["label"].replace("note_", "").replace("rest_", "") + (" (dotted)" if t["dotted"] else ""),
                         "beats": t["beats"]})
    table = pd.DataFrame(rows, columns=["staff", "type", "pitch", "MIDI", "duration", "beats"])

    stem = f"sheet2sound_{int(time.time() * 1000)}"
    midi_path, wav_path, renderer = audio.render(res.flat_tokens, OUT, tempo=tempo, stem=stem)
    clefs = [c["pred"] for c in res.comps if c.get("pred") in C.CLEF_CLASSES]
    n_notes = sum(1 for t in res.flat_tokens if t["type"] == "note")
    n_rests = len(res.flat_tokens) - n_notes
    tm = res.timings
    summary = (f"**{len(s1['staves'])} staves · {n_notes} notes · {n_rests} rests** · "
               f"clefs detected: {', '.join(sorted(set(c[5:].upper() for c in clefs))) or 'none (treble assumed)'} · "
               f"clef used: {clef_choice} · classifier: **{used}**{' (fallback)' if clf_note else ''}  \n"
               f"Tempo {tempo} BPM, 4/4 assumed · audio: **{renderer}** · "
               f"time: stage 1 {tm['stage1']:.2f}s, stage 2 {tm['stage2']:.2f}s, total {tm['total']:.2f}s")
    return str(wav_path), str(midi_path), gallery, table, summary


EXAMPLES = sorted(str(p) for p in (C.ROOT / "examples").glob("*.png"))

with gr.Blocks(title="Sheet2Sound") as demo:
    gr.Markdown("# Sheet2Sound\nHandwritten or printed sheet music → staff detection (Hough) → "
                "notehead localization (contours/blobs) → pitch + duration (HOG + SVM or CNN) → MIDI → audio.")
    with gr.Row():
        with gr.Column(scale=1):
            inp = gr.Image(label="Sheet music image", type="numpy", sources=["upload", "webcam", "clipboard"])
            clf_choice = gr.Radio(list(CLASSIFIERS), value="Classical (HOG + SVM)", label="Symbol classifier")
            clef = gr.Dropdown(list(CLEFS), value="Auto-detect", label="Clef")
            tempo = gr.Slider(40, 200, value=C.DEFAULT_TEMPO, step=1, label="Tempo (BPM)")
            btn = gr.Button("Recognize and play", variant="primary")
            if EXAMPLES:
                gr.Examples(EXAMPLES, inputs=inp, label="Examples")
        with gr.Column(scale=2):
            summary = gr.Markdown()
            audio_out = gr.Audio(label="Playback", type="filepath", autoplay=True)
            midi_out = gr.File(label="MIDI file")
            gallery = gr.Gallery(label="Pipeline stages", columns=2, height="auto", object_fit="contain")
            table = gr.Dataframe(label="Recognized sequence (reading order)", wrap=True)
    btn.click(recognize, [inp, clef, tempo, clf_choice], [audio_out, midi_out, gallery, table, summary])

if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    demo.launch(server_name="127.0.0.1", server_port=7860, allowed_paths=[str(OUT)])
