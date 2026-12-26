"""Map completion: guess what is in cells the sonar has not seen clearly.

Every feature is computed for the whole grid at once with image filters, so a
full-map prediction takes a few milliseconds instead of seconds.
"""

import numpy as np
from scipy import ndimage
from sklearn.ensemble import HistGradientBoostingClassifier

from . import config as C

RADII = (1, 2, 4, 7)
_MAXD = 15.0


def grid_features(L):
    """(rows*cols, F) feature matrix from a log-odds grid."""
    rows, cols = L.shape
    p = 1.0 / (1.0 + np.exp(-L))
    occ = (L > C.KNOWN_THRESHOLD).astype(np.float32)
    free = (L < -C.KNOWN_THRESHOLD).astype(np.float32)
    known = occ + free
    feats = [L / C.L_CLAMP, p, occ, free]
    for r in RADII:
        size = 2 * r + 1
        # mode="constant", cval=1 for occ: outside the map is a wall
        feats.append(ndimage.uniform_filter(occ, size, mode="constant", cval=1.0))
        feats.append(ndimage.uniform_filter(free, size, mode="constant", cval=0.0))
        feats.append(ndimage.uniform_filter(known, size, mode="constant", cval=1.0))
        feats.append(ndimage.uniform_filter(p, size, mode="nearest"))
    d_occ = ndimage.distance_transform_edt(occ == 0) if occ.any() else np.full(L.shape, _MAXD)
    d_free = ndimage.distance_transform_edt(free == 0) if free.any() else np.full(L.shape, _MAXD)
    feats.append(np.minimum(d_occ, _MAXD) / _MAXD)
    feats.append(np.minimum(d_free, _MAXD) / _MAXD)
    rr, cc = np.mgrid[0:rows, 0:cols]
    border = np.minimum.reduce([rr, cc, rows - 1 - rr, cols - 1 - cc]).astype(np.float32)
    feats.append(np.minimum(border, _MAXD) / _MAXD)
    # Is this cell "shadowed": occupied on one side and free on the opposite side?
    for dr, dc in [(0, 1), (1, 0), (1, 1), (1, -1)]:
        a = ndimage.shift(occ, (dr * 2, dc * 2), order=0, cval=1.0)
        b = ndimage.shift(free, (-dr * 2, -dc * 2), order=0, cval=0.0)
        feats.append(a * b + ndimage.shift(occ, (-dr * 2, -dc * 2), order=0, cval=1.0)
                     * ndimage.shift(free, (dr * 2, dc * 2), order=0, cval=0.0))
    return np.stack(feats, axis=-1).reshape(rows * cols, -1).astype(np.float32)


class CompletionModel:
    def __init__(self, model=None):
        self.model = model

    @classmethod
    def train(cls, X, y, seed=0):
        m = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.08,
                                           max_leaf_nodes=48, l2_regularization=1.0,
                                           early_stopping=True, random_state=seed)
        m.fit(X, y)
        return cls(m)

    def predict(self, L):
        """P(occupied) for every cell, shape (rows, cols)."""
        proba = self.model.predict_proba(grid_features(L))[:, 1]
        return proba.reshape(L.shape).astype(np.float32)


def fuse(L, completion_proba):
    """Final AI map: trust the sonar where it is confident, else the model."""
    sensor_p = 1.0 / (1.0 + np.exp(-L))
    trust = np.clip(np.abs(L) / 2.0, 0.0, 1.0)
    return trust * sensor_p + (1 - trust) * completion_proba
