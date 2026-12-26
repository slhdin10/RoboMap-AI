"""Ultrasonic sensor physics in 3D: a cone-shaped beam that returns an echo waveform.

The sensor sits on a pan/tilt servo, so it scans left-right AND up-down.

The sensor does not return a clean distance. It returns the envelope of the
received signal over time, like an oscilloscope trace from a real HC-SR04
receiver. The trace contains:
  * echoes from every surface inside the cone, weaker at the cone's edges,
    weaker with distance, and much weaker when the surface is hit at an angle
    (sound reflects like a mirror, so oblique walls are often "invisible");
  * transducer ring-down in the first centimetres (blind zone);
  * electronic noise, random spikes and occasional multipath ghosts.
A model then has to read that trace and say where the obstacle is.
"""

from dataclasses import dataclass

import numpy as np

from . import config as C

# Sub-rays fill a circular cone: a grid of (horizontal, vertical) offsets
_g = np.arange(-C.BEAM_HALF_ANGLE, C.BEAM_HALF_ANGLE + 1e-6, C.CONE_STEP)
_A, _B = np.meshgrid(_g, _g)
_keep = _A ** 2 + _B ** 2 <= C.BEAM_HALF_ANGLE ** 2 + 1e-6
OFF_H = np.radians(_A[_keep])          # horizontal offset of each sub-ray
OFF_V = np.radians(_B[_keep])          # vertical offset
_OFF = np.hypot(OFF_H, OFF_V)
_BEAM_SIGMA = np.radians(C.BEAM_HALF_ANGLE / 2.0)
_BEAM_W = np.exp(-0.5 * (_OFF / _BEAM_SIGMA) ** 2)
_STEPS = np.arange(C.RAY_STEP, C.MAX_RANGE, C.RAY_STEP)
_BIN_R = (np.arange(C.WAVE_BINS) + 0.5) * C.MAX_RANGE / C.WAVE_BINS
_BIN_W = C.MAX_RANGE / C.WAVE_BINS
_RING = np.where(np.arange(C.WAVE_BINS) < 5, 0.55 * np.exp(-np.arange(C.WAVE_BINS) / 1.3), 0.0)
BLIND_ZONE_BINS = 4
CLASSIC_THRESHOLD = 0.12


@dataclass
class Ping:
    x: float
    y: float
    angle: float              # absolute beam direction (pan), degrees
    tilt: float               # beam elevation, degrees
    waveform: np.ndarray      # (WAVE_BINS,) received envelope
    true_dist: float          # nearest surface in the cone (MAX_RANGE if none)
    ray_dist: np.ndarray      # per-ray hit distance (for drawing)
    ray_dir: np.ndarray       # (n, 3) unit direction of each sub-ray
    classic_dist: float       # naive threshold detector, for comparison


def dist_to_class(d):
    d = np.asarray(d, dtype=np.float32)
    cls = np.floor(d / (C.MAX_RANGE / C.DIST_BINS)).astype(np.int64)
    return np.where(d >= C.MAX_RANGE - 1e-3, C.DIST_BINS, np.clip(cls, 0, C.DIST_BINS - 1))


def class_to_dist(k):
    k = np.asarray(k)
    return np.where(k >= C.DIST_BINS, C.MAX_RANGE, (k + 0.5) * C.MAX_RANGE / C.DIST_BINS)


def time_axis_ms():
    """Round-trip time of each waveform sample, in milliseconds."""
    return 2 * (_BIN_R / 100.0) / C.SPEED_OF_SOUND * 1000.0


def classic_detect(waveform):
    above = np.nonzero(waveform[BLIND_ZONE_BINS:] > CLASSIC_THRESHOLD)[0]
    if len(above) == 0:
        return C.MAX_RANGE
    return float(_BIN_R[above[0] + BLIND_ZONE_BINS])


def beam_dirs(pan_deg, tilt_deg):
    """Unit vectors of every sub-ray, shape (n, 3)."""
    yaw, pitch = np.radians(pan_deg), np.radians(tilt_deg)
    f = np.array([np.cos(pitch) * np.cos(yaw), np.cos(pitch) * np.sin(yaw), np.sin(pitch)])
    r = np.array([-np.sin(yaw), np.cos(yaw), 0.0])
    u = np.cross(r, f)
    d = f[None] + np.tan(OFF_H)[:, None] * r[None] + np.tan(OFF_V)[:, None] * u[None]
    return d / np.linalg.norm(d, axis=1, keepdims=True)


def ping(world, x, y, pan_deg, tilt_deg, rng, z=C.SENSOR_Z):
    """Fire one ultrasonic burst in 3D and return what the receiver hears."""
    d = beam_dirs(pan_deg, tilt_deg)
    px = x + d[:, 0:1] * _STEPS[None]
    py = y + d[:, 1:2] * _STEPS[None]
    pz = z + d[:, 2:3] * _STEPS[None]
    iz, iy, ix = world.vox_index(px, py, pz)
    solid = world.vox[iz, iy, ix]
    hit = solid.any(axis=1)
    idx = solid.argmax(axis=1)
    n = np.arange(len(d))
    hz, hy, hx = iz[n, idx], iy[n, idx], ix[n, idx]
    floor = hz == 0                       # the floor absorbs the sound (carpet / no echo)
    echo = hit & ~floor
    dist = np.where(hit, _STEPS[idx], C.MAX_RANGE)

    normal_dot = d[:, 0] * world.nx[hz, hy, hx] + d[:, 1] * world.ny[hz, hy, hx] + d[:, 2] * world.nz[hz, hy, hx]
    cos_inc = np.clip(-normal_dot, 0.0, 1.0)
    reflect = 0.12 + 0.88 * cos_inc ** 4
    atten = 1.0 / (1.0 + (dist / 110.0) ** 2)
    amp = np.where(echo, _BEAM_W * reflect * atten, 0.0) / _BEAM_W.sum() * 6.0
    amp *= rng.uniform(0.8, 1.2)

    sigma = 1.3 * _BIN_W
    wave = (amp[:, None] * np.exp(-0.5 * ((_BIN_R[None, :] - dist[:, None]) / sigma) ** 2)).sum(0)
    if rng.random() < 0.12 and echo.any():
        main = dist[echo].min() * rng.uniform(1.5, 2.0)
        if main < C.MAX_RANGE:
            wave += 0.35 * wave.max() * np.exp(-0.5 * ((_BIN_R - main) / sigma) ** 2)
    if rng.random() < 0.05:
        wave[rng.integers(BLIND_ZONE_BINS, C.WAVE_BINS)] += rng.uniform(0.15, 0.45)
    wave += _RING * rng.uniform(0.8, 1.2)
    wave = np.abs(wave + rng.normal(0, 0.025, C.WAVE_BINS)).astype(np.float32)

    true_dist = float(dist[echo].min()) if echo.any() else C.MAX_RANGE
    return Ping(x, y, pan_deg, tilt_deg, wave, true_dist, np.where(echo, dist, np.where(hit, dist, C.MAX_RANGE)),
                d, classic_detect(wave))
