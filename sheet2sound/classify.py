"""HOG + SVM symbol classifier (notes by duration, rests, clefs, other)."""
import joblib
import numpy as np
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from . import config as C

MODEL_PATH = C.MODELS / "hog_svm.joblib"


def make_svm(C_=10.0, gamma="scale"):
    return make_pipeline(StandardScaler(), SVC(C=C_, gamma=gamma, kernel="rbf", class_weight="balanced",
                                               probability=False, cache_size=2000))


class SymbolClassifier:
    name = "classical"

    def __init__(self, model=None, path=MODEL_PATH):
        self.model = model if model is not None else joblib.load(path)

    def predict(self, X):
        if len(X) == 0:
            return np.array([], dtype=object)
        return self.model.predict(np.asarray(X, np.float32))

    def predict_candidates(self, sym, d, items, lab=None):
        """Same interface as CNNClassifier: items are dicts with kind, bbox, optional label_id."""
        from .crops import raw_crop
        from .features import hog_features
        return self.predict([hog_features(raw_crop(it["kind"], sym, it["bbox"], d, lab, it.get("label_id")))
                             for it in items])

    def save(self, path=MODEL_PATH):
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.model, path)


CNN_PATHS = {"cnn": C.MODELS / "cnn_baseline.pt", "cnn_context": C.MODELS / "cnn_context.pt"}


def load_classifier(name="classical"):
    """Return (classifier, note). 'classical' = HOG+SVM; 'cnn' / 'cnn_context' = PyTorch CNN.
    A missing or unloadable CNN checkpoint falls back to the classical classifier, and the note
    says so; the classical model itself is required."""
    if name == "classical":
        return SymbolClassifier(), ""
    path = CNN_PATHS.get(name)
    if path is None:
        raise ValueError(f"unknown classifier {name!r}")
    if not path.exists():
        return SymbolClassifier(), (f"CNN checkpoint {path.name} not found (train it with "
                                    f"scripts/train_cnn.py); using the classical HOG+SVM classifier.")
    try:
        from .cnn import CNNClassifier
        return CNNClassifier(path), ""
    except Exception as e:  # torch missing, corrupt checkpoint, class mismatch
        return SymbolClassifier(), f"Could not load {path.name} ({e}); using the classical HOG+SVM classifier."
