RoboMap AI

An autonomous miniature robot car explores a room using a 3D ultrasonic sensor. A neural network interprets the echoes and reconstructs the environment in both 2D and 3D. Rescue mode analyzes images of dangerous environments (fires, abandoned hotels, etc.) and calculates potential evacuation routes, prioritizing safer exits.

A small self-driving car maps unknown environments in 3D using ultrasonic sensing and artificial intelligence. Its rescue mode analyzes images of dangerous places and generates suggested evacuation routes.

Installation and Launch

bash

pip install -r requirements.txt
python main.py                     # Starts the car in autopilot mode
python main.py --seed 42           # Generates a random room
python main.py --manual            # Keyboard-controlled driving
python -m robomap.train            # Retrains the models (~3 min)


If the saved models were created using a different scikit-learn version, main.py automatically retrains them (approximately 1–2 minutes).

Interface Buttons (v3.3)

Located in the top-right corner of the application window:

- DOWNLOAD MAP (or Ctrl+D): Exports the predicted map to exports/robomap_map_<date>.zip, containing:
  - map_2d.png: Top-down map view.
  - map_3d.png: High-resolution 3D visualization.
  - map_3d.obj and .mtl: 3D model in meters, compatible with Blender and Windows 3D Viewer.
  - map_data.npz: NumPy grids containing AI probabilities, occupied voxels, and explored areas.
  - map_info.json: Environment dimensions, accuracy, and, in rescue mode, hazards, exits, and evacuation routes.
  - README.txt: Description of the exported files.
- PHOTO > 3D PLAN (or O): Select an image or drag and drop it into the application. The main result is a ranked list of potential evacuation routes (1, 2, 3), with the safest estimated route first. Routes are displayed on a 3D plan and include direction, distance, proximity to fire, and whether an exit was detected in the image or assumed.Fire and smoke are used to identify and penalize dangerous routes. Without Claude, local image analysis detects EXIT signs, windows, some doors, and the assumed entrance. With Claude enabled (ant auth login), the system can perform more advanced image interpretation, including doors, corridors, and stairs.
- EXPLORE WITH THE CAR: Sends the robot into the reconstructed environment to explore and check the plan using its own ultrasonic sensor.
- NORMAL ROOM: Returns to the standard simulation environment.

Launch directly with an image:

bash

python main.py --photo house.jpg


Reopen a previously saved analysis:

bash

python main.py --plan rescue_out/.../scene.json


Smoother Robot Movement (v3.2)

The movement system includes gradual acceleration and braking, as well as pure-pursuit path following.

Across six simulated rooms, each tested for two minutes, the robot achieved approximately 28 stops instead of around 300, with zero wall collisions in the reported tests.

Emergency Rescue Mode (Image Analysis)

Run the rescue analysis using Claude Vision:

bash

python -m robomap.rescue photo1.jpg photo2.jpg


Run offline image analysis without online AI:

bash

python -m robomap.rescue photo.jpg --offline


Run the built-in demonstration (a simulated house fire):

bash

python -m robomap.rescue --demo


Send the reconstructed environment to the robot:

bash

python main.py --scenario rescue_out/scene.json


AI Requirements

Advanced image analysis uses the Claude API (claude-opus-5-6) and requires authentication credentials.

bash

ant auth login


Alternatively, configure the ANTHROPIC_API_KEY environment variable.

Claude CLI documentation: https://platform.claude.com/docs/en/cli-sdks-libraries/cli/quickstart

Claude Opus 5.6 requires an organization with 30-day data retention. Server-side refusal fallbacks are enabled (fallbacks="default").

Rescue Analysis Outputs

Results are saved in the rescue_out/ directory:

- report.html: Complete interactive analysis report.
- plan.png: Top-down visualization showing hazards, exits, and the safest estimated route.
- photo_N.png: Original images annotated with detected hazards and exits.
- scene.json: Structured environment data.

How Rescue Mode Works

Claude analyzes the image and returns structured data using a Pydantic schema, including:

- Room dimensions and furniture.
- Hazards, their severity, and estimated danger radius.
- Possible exits and their status.
- People detected in the environment.
- Safety recommendations.

The program converts the analysis into a grid and assigns a danger cost to each area. Severe hazards, such as fire and structural collapse, block their central danger zones.

Dijkstra's algorithm calculates potential routes from each person's position to available exits.

During simulation, the evacuation routes are recalculated every second using the map reconstructed by the robot. The robot avoids designated fire zones.

Controls

Key | Action
TAB | Toggle autopilot on/off
W / S | Move forward / backward in manual mode
A / D | Turn left / right in manual mode
V | Switch main view: environment ↔ 3D map
T | Switch 3D view: robot map ↔ actual room
Q / E | Rotate the 3D camera
M | Toggle AI map overlay
N | Generate a new room
R | Clear the map
O | Analyze a photo and generate a 3D plan
Ctrl+D | Download the map
SPACE | Pause / resume
P | Take a screenshot
ESC | Exit

System Architecture and Processing Pipeline

1. robomap/world.py – 3D Environment: Generates rooms containing boxes and cylinders with different heights, including tables with legs, wall shelves, and pillars. The robot can travel underneath tables.
2. robomap/sonar.py – Ultrasonic Sensor: Simulates a servo-mounted pan/tilt sensor with a 30° detection cone containing 29 rays. It scans horizontally at four tilt angles (-3°, 8°, 20°, and 34°). Echo simulation includes attenuation, weaker reflections from angled surfaces, floor absorption, noise, and ghost echoes.
3. robomap/echo_model.py – Neural Network: Uses a multilayer perceptron (MLP) to interpret ultrasonic echoes and estimate a probability distribution over obstacle distances.
4. robomap/mapping.py – 3D Mapping: Builds a probabilistic 3D voxel map using 10 cm cells and log-odds occupancy estimation, covering heights from 0 to 2 meters. It also generates a floor-level projection for navigation.
5. robomap/completion.py – AI Map Completion: Estimates obstacles in unexplored areas using machine learning. Predicted areas are displayed in purple.
6. robomap/explorer.py – Autonomous Navigation: Implements frontier-based exploration, path planning through free space, emergency braking based on ultrasonic echoes and map information, collision memory, and obstacle avoidance.
7. robomap/render3d.py – 3D Visualization: Displays an isometric 3D reconstruction, with colors representing obstacle heights.
8. robomap/rescue.py and robomap/rescue_layer.py – Emergency Assistance: Handle image analysis, environment reconstruction, hazard identification, and evacuation-route planning.

Experimental Results

Results obtained in previously unseen simulated rooms:

Metric | AI-Based Approach | Reference Method
Mean ultrasonic distance error | 26 cm | 38 cm (traditional threshold method)
Overall map accuracy | 91.5% | 80.8% (sensor only)
Accuracy in unexplored areas | 85% | 69% (assuming all unseen cells are free)

Autonomous Navigation Performance

At a maximum speed of 72 cm/s, the robot explores approximately 97–99% of the floor area in most tested rooms within two minutes, with 0–1 recorded collisions.

The navigation system:

- Brakes when the front ultrasonic sensor detects an obstacle.
- Uses its reconstructed map to anticipate collisions.
- Remembers previous collision locations.
- Plans paths through the center of available free space.

Limitations and Future Development

RoboMap AI is currently a simulation-based prototype. Its ultrasonic sensor, robot movement, and mapping pipeline are simulated rather than physically implemented.

Future improvements include:

- Building a physical robot prototype using an ESP32 or Arduino and an ultrasonic sensor.
- Improving local detection of doors, stairs, and other architectural elements.
- Using multiple images to improve depth estimation and 3D reconstruction.
- Supporting multi-floor environments and stair-based evacuation planning.
- Testing the system in more realistic environments.

Important: Evacuation routes are experimental AI-generated suggestions. They must be verified by qualified emergency professionals and must never replace official emergency instructions.

RoboMap AI — Exploring the Unknown. Mapping the Environment. Supporting Safer Evacuation.

