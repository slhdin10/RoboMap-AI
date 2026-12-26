"""Neural network that reads an echo waveform and predicts where the obstacle is.

Output: a probability for each distance bin (DIST_BINS classes) plus one
"no echo / nothing in range" class. Keeping the full distribution, not just
the best guess, lets the mapper know how sure the model is.
"""

import numpy as np
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

from . import config as C
from .sonar import _BIN_R

_TVG = (_BIN_R / 100.0) ** 2   # time-varying gain, like real sonar receivers


def features(waves):
    waves = np.atleast_2d(waves).astype(np.float32)
    return np.hstack([waves, np.log1p(waves * _TVG * 20.0)])


class EchoModel:
    N_CLASSES = C.DIST_BINS + 1

    def __init__(self, pipeline=None):
        self.pipe = pipeline

    @classmethod
    def train(cls, waves, labels, seed=0, verbose=False):
        mlp = MLPClassifier(hidden_layer_sizes=(128, 96), alpha=1e-4,
                            batch_size=256, learning_rate_init=2e-3,
                            max_iter=60, early_stopping=True,
                            n_iter_no_change=6, random_state=seed, verbose=verbose)
        pipe = make_pipeline(StandardScaler(), mlp)
        pipe.fit(features(waves), labels)
        return cls(pipe)

    def predict_proba(self, waves):
        raw = self.pipe.predict_proba(features(waves))
        full = np.zeros((raw.shape[0], self.N_CLASSES), dtype=np.float32)
        full[:, self.pipe.classes_] = raw
        return full

    @staticmethod
    def expected_dist(proba):
        """Most likely distance (cm) from a probability row."""
        k = int(np.argmax(proba))
        return float(C.MAX_RANGE if k >= C.DIST_BINS else (k + 0.5) * C.MAX_RANGE / C.DIST_BINS)
