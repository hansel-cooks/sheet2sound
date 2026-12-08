"""Tests for the CNN classifier: preprocessing consistency, class mapping, checkpoint loading,
fallback and integration with the pipeline and the demo app."""
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from sheet2sound import classify, config as C, pipeline as P  # noqa: E402
from sheet2sound.cnn import CNNClassifier, SymbolCNN, augment, save_checkpoint, to_tensor  # noqa: E402
from sheet2sound.crops import CONTEXT_SHAPE, BASELINE_SHAPE, make_crop, raw_crop  # noqa: E402
from sheet2sound.features import hog_features, note_crop, to_canvas  # noqa: E402

D = 20  # staff space of the synthetic page


def synthetic_note(stem_down=False):
    """Staff-removed image with one filled head and a stem (up or down) plus a flag."""
    sym = np.zeros((300, 200), np.uint8)
    cx, cy = 100, 150
    cv2.ellipse(sym, (cx, cy), (11, 8), -20, 0, 360, 255, -1)
    if stem_down:
        cv2.line(sym, (cx - 10, cy), (cx - 10, cy + 70), 255, 2)
        cv2.line(sym, (cx - 10, cy + 70), (cx + 5, cy + 50), 255, 3)
    else:
        cv2.line(sym, (cx + 10, cy), (cx + 10, cy - 70), 255, 2)
        cv2.line(sym, (cx + 10, cy - 70), (cx + 25, cy - 50), 255, 3)
    return sym, (cx - 12, cy - 9, cx + 12, cy + 9)


def test_baseline_crop_is_the_hog_canvas():
    sym, bbox = synthetic_note()
    raw = note_crop(sym, bbox, D)
    assert np.array_equal(make_crop("baseline", "note", sym, bbox, D), to_canvas(raw))
    assert np.array_equal(raw_crop("note", sym, bbox, D), raw)
    assert make_crop("baseline", "note", sym, bbox, D).shape == BASELINE_SHAPE


def test_dataset_builder_uses_inference_crops():
    from build_crop_dataset import item_record
    sym, bbox = synthetic_note(stem_down=True)
    base, ctx, hog, label, src, kind = item_record("note", "note_eighth", "gt_note", sym, bbox, D)
    assert np.array_equal(base, make_crop("baseline", "note", sym, bbox, D))
    assert np.array_equal(ctx, make_crop("context", "note", sym, bbox, D))
    assert np.allclose(hog, hog_features(raw_crop("note", sym, bbox, D)))


def test_context_crop_puts_head_at_bottom():
    for down in (False, True):
        sym, bbox = synthetic_note(stem_down=down)
        c = make_crop("context", "note", sym, bbox, D)
        assert c.shape == CONTEXT_SHAPE
        rows = np.nonzero(c.sum(1))[0]
        centre = CONTEXT_SHAPE[0] / 2
        # the stem extends upwards from the head in both cases
        assert rows.min() < centre - 10 and rows.max() < centre + 10


def test_to_tensor_and_augment_shapes():
    imgs = np.full((4,) + BASELINE_SHAPE, 255, np.uint8)
    t = to_tensor(imgs)
    assert t.shape == (4, 1) + BASELINE_SHAPE and float(t.max()) == 1.0 and t.dtype == torch.float32
    a = augment(t, torch.Generator().manual_seed(0))
    assert a.shape == t.shape and float(a.min()) >= 0.0 and float(a.max()) <= 1.0 + 1e-6


def test_checkpoint_roundtrip_and_class_mapping(tmp_path):
    torch.manual_seed(0)
    path = tmp_path / "cnn.pt"
    save_checkpoint(path, SymbolCNN(), "baseline", {"note": "untrained"})
    clf = CNNClassifier(path)
    sym, bbox = synthetic_note()
    pred = clf.predict_candidates(sym, D, [{"kind": "note", "bbox": bbox}])
    assert len(pred) == 1 and pred[0] in C.CLASSES
    assert list(clf.classes) == C.CLASSES


def test_checkpoint_with_other_class_order_is_refused(tmp_path):
    path = tmp_path / "bad.pt"
    save_checkpoint(path, SymbolCNN(), "baseline", {})
    ck = torch.load(path, weights_only=False)
    ck["classes"] = list(reversed(ck["classes"]))
    torch.save(ck, path)
    with pytest.raises(ValueError):
        CNNClassifier(path)


def test_missing_checkpoint_falls_back_to_classical(monkeypatch, tmp_path):
    if not classify.MODEL_PATH.exists():
        pytest.skip("classical model not trained")
    monkeypatch.setitem(classify.CNN_PATHS, "cnn", tmp_path / "missing.pt")
    clf, note = classify.load_classifier("cnn")
    assert isinstance(clf, classify.SymbolClassifier) and "not found" in note


def _classifiers():
    out = []
    if classify.MODEL_PATH.exists():
        out.append("classical")
    for k in ("cnn", "cnn_context"):
        if classify.CNN_PATHS[k].exists():
            out.append(k)
    return out


@pytest.mark.parametrize("name", _classifiers())
def test_pipeline_end_to_end_printed_example(name):
    clf, note = classify.load_classifier(name)
    assert note == ""
    res = P.run(cv2.imread(str(ROOT / "examples" / "printed_twinkle.png")), clf)
    notes = [t for t in res.flat_tokens if t["type"] == "note"]
    assert len(res.stage1["staves"]) == 1
    assert [t["name"] for t in notes] == ["C4", "C4", "G4", "G4", "A4", "A4", "G4",
                                          "F4", "F4", "E4", "E4", "D4", "D4", "C4"]
    assert all(t["label"] in C.NOTE_CLASSES for t in notes)


@pytest.mark.parametrize("choice", ["Classical (HOG + SVM)", "Deep learning (CNN)"])
def test_app_upload_to_audio(choice):
    if not classify.MODEL_PATH.exists():
        pytest.skip("classical model not trained")
    import app
    img = cv2.cvtColor(cv2.imread(str(ROOT / "examples" / "printed_twinkle.png")), cv2.COLOR_BGR2RGB)
    wav, mid, gallery, table, summary = app.recognize(img, "Auto-detect", 100, choice)
    assert Path(wav).stat().st_size > 1000 and Path(mid).exists()
    assert (table.type == "note").sum() == 14 and len(gallery) == 7
