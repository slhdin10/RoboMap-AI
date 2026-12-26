"""Generate simulated data and train both models.

    python -m robomap.train            # full training (a few minutes)
    python -m robomap.train --fast     # quick version (under a minute)
"""

import argparse
import os
import time

import joblib
import numpy as np
import sklearn

from . import config as C
from .completion import CompletionModel, grid_features
from .echo_model import EchoModel
from .mapping import LogOddsMap3D
from .sonar import class_to_dist, dist_to_class, ping
from .world import World

MODEL_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models")
ECHO_PATH = os.path.join(MODEL_DIR, "echo_model.joblib")
COMPLETION_PATH = os.path.join(MODEL_DIR, "completion_model.joblib")


def _worlds(n, rng):
    return [World.default() if i == 0 else World.random(rng) for i in range(n)]


# ----------------------------------------------------------------------
# 1. Echo model
# ----------------------------------------------------------------------
def echo_dataset(n_worlds, pings_per_world, rng):
    waves, labels = [], []
    for w in _worlds(n_worlds, rng):
        for _ in range(pings_per_world):
            x, y, a = w.random_free_pose(rng, clearance=C.ROBOT_RADIUS + 3)
            p = ping(w, x, y, a, float(rng.choice(C.TILTS)), rng)
            waves.append(p.waveform)
            labels.append(p.true_dist)
    return np.array(waves), np.array(labels, dtype=np.float32)


def train_echo(rng, fast):
    n_w, n_p = (30, 700) if fast else (90, 800)
    t = time.time()
    waves, dist = echo_dataset(n_w, n_p, rng)
    labels = dist_to_class(dist)
    split = int(len(waves) * 0.85)
    model = EchoModel.train(waves[:split], labels[:split])
    proba = model.predict_proba(waves[split:])
    pred = class_to_dist(proba.argmax(1))
    from .sonar import classic_detect
    classic = np.array([classic_detect(w) for w in waves[split:]])
    true = dist[split:]
    print(f"[echo] {len(waves)} pings, {time.time() - t:.0f}s")
    print(f"[echo] mean error  AI model: {np.abs(pred - true).mean():5.1f} cm   "
          f"classic threshold: {np.abs(classic - true).mean():5.1f} cm")
    print(f"[echo] within 10 cm  AI model: {(np.abs(pred - true) < 10).mean() * 100:4.1f}%   "
          f"classic: {(np.abs(classic - true) < 10).mean() * 100:4.1f}%")
    return model


# ----------------------------------------------------------------------
# 2. Map completion model
# ----------------------------------------------------------------------
def partial_map(world, echo, rng):
    """Map the world from a few random stops: pan sweeps at several tilts."""
    m = LogOddsMap3D()
    for _ in range(rng.integers(2, 9)):
        x, y, heading = world.random_free_pose(rng, clearance=C.ROBOT_RADIUS + 5)
        sweeps = rng.integers(2, 6)
        pans, tilts = [], []
        for s in range(sweeps):
            a = heading + np.arange(C.SWEEP_MIN, C.SWEEP_MAX + 1, C.SWEEP_STEP) + (180 if s % 2 else 0)
            pans.append(a)
            tilts.append(np.full(len(a), C.TILTS[s % len(C.TILTS)]))
        pans, tilts = np.concatenate(pans), np.concatenate(tilts)
        m.mark_free(x, y)
        pings = [ping(world, x, y, a, t, rng) for a, t in zip(pans, tilts)]
        proba = echo.predict_proba(np.array([p.waveform for p in pings]))
        for a, t, pr in zip(pans, tilts, proba):
            m.update(x, y, C.SENSOR_Z, a, t, pr)
    return m


def completion_dataset(echo, n_worlds, rng, per_world=2500):
    X, y, unknown = [], [], []
    for w in _worlds(n_worlds, rng):
        m = partial_map(w, echo, rng)
        foot = m.footprint()
        F = grid_features(foot)
        truth = w.truth_grid.ravel()
        unk = (np.abs(foot) <= C.KNOWN_THRESHOLD).ravel()
        # Oversample cells near what is already known: that is where guessing matters
        weight = np.where(unk, 2.0, 1.0)
        idx = rng.choice(len(truth), size=per_world, replace=False, p=weight / weight.sum())
        X.append(F[idx]); y.append(truth[idx]); unknown.append(unk[idx])
    return np.concatenate(X), np.concatenate(y), np.concatenate(unknown)


def train_completion(echo, rng, fast):
    n_train, n_test = (40, 8) if fast else (160, 25)
    t = time.time()
    X, y, _ = completion_dataset(echo, n_train, rng)
    Xt, yt, unk = completion_dataset(echo, n_test, rng)
    model = CompletionModel.train(X, y)
    pred = model.model.predict(Xt)
    sensor_only = (Xt[:, 0] > C.KNOWN_THRESHOLD / C.L_CLAMP).astype(int)
    print(f"[map]  {len(X)} cells, {time.time() - t:.0f}s")
    print(f"[map]  accuracy, all cells       AI: {(pred == yt).mean() * 100:4.1f}%   "
          f"sensor only: {(sensor_only == yt).mean() * 100:4.1f}%")
    print(f"[map]  accuracy, unseen cells    AI: {(pred[unk] == yt[unk]).mean() * 100:4.1f}%   "
          f"guess 'free': {(yt[unk] == 0).mean() * 100:4.1f}%")
    return model


def train_all(fast=False, seed=7):
    rng = np.random.default_rng(seed)
    os.makedirs(MODEL_DIR, exist_ok=True)
    echo = train_echo(rng, fast)
    joblib.dump({"model": echo, "sklearn": sklearn.__version__}, ECHO_PATH)
    comp = train_completion(echo, rng, fast)
    joblib.dump({"model": comp, "sklearn": sklearn.__version__}, COMPLETION_PATH)
    print("[done] models saved to", MODEL_DIR)
    return echo, comp


def load_or_train():
    """Load saved models; retrain (fast) if missing or from another sklearn version."""
    try:
        e, c = joblib.load(ECHO_PATH), joblib.load(COMPLETION_PATH)
        if e["sklearn"] == sklearn.__version__ == c["sklearn"]:
            return e["model"], c["model"]
        print("Saved models come from another scikit-learn version, retraining...")
    except FileNotFoundError:
        print("No saved models, training them now (about a minute)...")
    return train_all(fast=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--fast", action="store_true")
    train_all(fast=ap.parse_args().fast)
