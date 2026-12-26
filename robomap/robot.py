"""The car: a differential-drive base with an ultrasonic sensor on a pan/tilt servo."""

import math

import numpy as np

from . import config as C


class Robot:
    def __init__(self, x, y, angle=0.0):
        self.x, self.y, self.angle = float(x), float(y), float(angle)
        self.scan = C.SWEEP_MIN          # servo angle relative to the body
        self.scan_dir = 1.0
        self.tilt_idx = 0                # which elevation the sensor is scanning
        self.distance = 0.0              # odometer, cm
        self.blocked = False
        self.contacts = []
        self.frames_driving = 0
        self.v = 0.0                     # current speed, cm per frame
        self.w = 0.0                     # current turn rate, degrees per frame
        self.blocked_reversing = False

    @property
    def tilt(self):
        return C.TILTS[self.tilt_idx]

    @property
    def beam_angle(self):
        return self.angle + self.scan

    def drive(self, v_target, w_target, world):
        """Smooth motion: speed and turn rate ramp toward their targets.

        v in cm per frame (negative = reverse), w in degrees per frame."""
        dv = v_target - self.v
        limit = C.ACCEL if abs(v_target) > abs(self.v) and v_target * self.v >= 0 else C.DECEL
        self.v += max(-limit, min(limit, dv))
        self.w += max(-C.TURN_ACCEL, min(C.TURN_ACCEL, w_target - self.w))
        self.angle = (self.angle + self.w) % 360
        self.frames_driving = self.frames_driving + 1 if self.v > 0.3 else 0
        self.blocked = False
        if abs(self.v) < 1e-3:
            return
        rad = math.radians(self.angle)
        nx = self.x + self.v * math.cos(rad)
        ny = self.y + self.v * math.sin(rad)
        if world.collides(nx, ny):        # bumper: which side touched?
            self.blocked = True
            self.blocked_reversing = self.v < 0
            a = np.linspace(0, 2 * np.pi, 24, endpoint=False)
            hit = world.is_solid(nx + (C.ROBOT_RADIUS + 1) * np.cos(a), ny + (C.ROBOT_RADIUS + 1) * np.sin(a))
            self.contacts = np.degrees(a[hit]).tolist()
            self.v = 0.0
            return
        self.distance += math.hypot(nx - self.x, ny - self.y)
        self.x, self.y = nx, ny

    def sweep(self):
        """Move the servo one step. While driving it watches the road ahead
        (narrow, low sweep); when the car stops or turns it scans everything in 3D."""
        driving = self.frames_driving > 10
        lo, hi = (-40.0, 40.0) if driving else (C.SWEEP_MIN, C.SWEEP_MAX)
        self.scan += self.scan_dir * C.SWEEP_STEP
        if self.scan >= hi or self.scan <= lo:
            self.scan = max(lo, min(hi, self.scan))
            self.scan_dir *= -1
            n = 2 if driving else len(C.TILTS)          # driving: only the two low elevations
            self.tilt_idx = (self.tilt_idx + 1) % n
