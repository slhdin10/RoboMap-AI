"""Shared constants. Units: 1 world pixel = 1 cm."""

# World
WORLD_W = 1000          # cm
WORLD_H = 700           # cm
RASTER_RES = 2          # cm per physics raster pixel
WALL_THICKNESS = 10     # cm

# Occupancy map
CELL = 10               # cm per map cell
MAP_COLS = WORLD_W // CELL
MAP_ROWS = WORLD_H // CELL

# Ultrasonic sensor (roughly an HC-SR04)
SPEED_OF_SOUND = 343.0          # m/s
MAX_RANGE = 300.0               # cm
BEAM_HALF_ANGLE = 15.0          # degrees
SUB_RAYS = 21                   # rays sampled inside the cone
RAY_STEP = 2.0                  # cm
WAVE_BINS = 96                  # samples in the echo waveform
DIST_BINS = 48                  # classes for the echo model (+1 for "no echo")
SWEEP_MIN = -90.0
SWEEP_MAX = 90.0
SWEEP_STEP = 3.0                # degrees per ping

# Log-odds mapping
L_OCC = 0.85
L_FREE = 0.45
L_CLAMP = 4.0
KNOWN_THRESHOLD = 0.4

# Robot
ROBOT_RADIUS = 15.0
ROBOT_SPEED = 1.2           # cm per frame (72 cm/s at 60 FPS)
ROBOT_TURN = 3.0            # max turn rate, degrees per frame
ACCEL = 0.04                # cm per frame^2 (speeding up)
DECEL = 0.10                # cm per frame^2 (braking)
TURN_ACCEL = 0.35           # degrees per frame^2

# 3D (v3)
WORLD_Z = 250           # room height, cm
VOX = 5                 # cm per physics voxel
SENSOR_Z = 15.0         # sensor height above the floor, cm
ROBOT_HEIGHT = 20.0     # anything lower than this blocks the car
MAP_Z_CELL = 10         # cm per 3D map layer
MAP_LAYERS = 20         # 3D map covers 0..200 cm
FOOT_LAYERS = 2         # layers that block the car (0..20 cm)
TILTS = (-3.0, 8.0, 20.0, 34.0)   # sensor tilt for successive sweeps, degrees
CONE_STEP = 5.0         # angular spacing of the 3D sub-rays, degrees
