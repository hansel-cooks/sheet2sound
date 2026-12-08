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
    def __init__(self, model=None, path=MODEL_PATH):
        self.model = model if model is not None else joblib.load(path)

    def predict(self, X):
        if len(X) == 0:
            return np.array([], dtype=object)
        return self.model.predict(np.asarray(X, np.float32))

    def save(self, path=MODEL_PATH):
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.model, path)
