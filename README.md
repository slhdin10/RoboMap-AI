# 🤖 RoboMap AI

### Exploring the Unknown. Mapping the Environment. Supporting Safer Evacuation.

RoboMap AI is an autonomous miniature robot car simulation that explores unknown environments using 3D ultrasonic sensing and artificial intelligence.

A neural network interprets ultrasonic echoes to reconstruct the surrounding environment in both 2D and 3D.

The system also features an experimental **Emergency Rescue Mode**, which analyzes images of dangerous environments (fires, abandoned hotels, damaged buildings, etc.) and generates potential evacuation routes, prioritizing safer exits.

---

## 🎥 Project Demonstration

<!-- DELETE THIS LINE, THEN DRAG AND DROP RoboMap_AI_demo.mp4 HERE IN THE GITHUB EDITOR -->

---

## ✨ Main Features

### 🚗 1. Autonomous Exploration

- Autonomous navigation in randomly generated rooms.
- 3D ultrasonic sensor with horizontal and vertical scanning.
- Neural network-based interpretation of ultrasonic echoes.
- Real-time obstacle detection and avoidance.
- Frontier-based exploration.
- Collision memory and emergency braking.
- Gradual acceleration and braking.
- Pure-pursuit path following.

### 🗺️ 2. AI-Based 2D and 3D Mapping

- Probabilistic 3D voxel reconstruction.
- 10 cm mapping resolution.
- Obstacle height estimation.
- Floor-level navigation maps.
- AI-based completion of unexplored areas.
- Real-time 3D visualization.
- Exportable maps compatible with Blender and Windows 3D Viewer.

### 🚨 3. Emergency Rescue Mode

RoboMap AI analyzes images of dangerous environments and generates experimental evacuation plans.

Features include:

- Fire and smoke detection.
- Detection of possible exits, windows, doors, and corridors.
- Room and furniture reconstruction.
- Hazard severity estimation.
- Identification of people in the environment.
- Danger-zone estimation.
- Multiple potential evacuation routes.
- Route ranking based on estimated safety.
- 3D evacuation plan visualization.

Claude Vision provides advanced image interpretation, while offline analysis is also available.

### 🤝 4. Robot-Assisted Rescue Verification

The reconstructed environment can be sent to the autonomous robot.

The robot can:

- Explore the simulated environment.
- Verify parts of the reconstructed map using ultrasonic sensing.
- Update the environment representation.
- Recalculate potential evacuation routes.
- Avoid designated dangerous areas.

---

## 🚀 Installation and Launch

### Requirements

- Python 3
- pip
- Git

### 1. Clone the repository

```bash
git clone https://github.com/slhdin10/RoboMap-AI.git
cd RoboMap-AI
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Launch RoboMap AI

Start autonomous exploration:

```bash
python main.py
```

Generate a random room:

```bash
python main.py --seed 42
```

Start manual driving mode:

```bash
python main.py --manual
```

Retrain the AI models:

```bash
python -m robomap.train
```

Model training takes approximately 3 minutes.

> **Note:** If saved models were created using a different scikit-learn version, the application automatically retrains them (approximately 1–2 minutes).

---

## 📸 Emergency Rescue Mode

Analyze an image:

```bash
python main.py --photo house.jpg
```

Run rescue analysis using Claude Vision:

```bash
python -m robomap.rescue photo1.jpg photo2.jpg
```

Offline image analysis:

```bash
python -m robomap.rescue photo.jpg --offline
```

Built-in demonstration:

```bash
python -m robomap.rescue --demo
```

Reopen a previous analysis:

```bash
python main.py --plan rescue_out/.../scene.json
```

Send the reconstructed environment to the robot:

```bash
python main.py --scenario rescue_out/scene.json
```

---

## 🧠 AI Requirements

Advanced image analysis uses the Claude API.

The configured model is `claude-opus-5-6`.

Authentication:

```bash
ant auth login
```

Alternatively, configure the environment variable:

```bash
export ANTHROPIC_API_KEY="your_api_key"
```

Claude Opus 5.6 requires an organization with 30-day data retention. Server-side refusal fallbacks are enabled (`fallbacks="default"`).

Documentation: [Claude CLI quickstart](https://platform.claude.com/docs/en/cli-sdks-libraries/cli/quickstart)

---

## 🖥️ Application Interface (v3.3)

The following buttons are available in the top-right corner:

| Button | Function |
|---|---|
| DOWNLOAD MAP | Exports the reconstructed map |
| PHOTO > 3D PLAN | Analyzes an image and generates a 3D evacuation plan |
| EXPLORE WITH THE CAR | Sends the robot to explore and verify the environment |
| NORMAL ROOM | Returns to the standard simulation |

### Download Map

Press `Ctrl+D` to export the predicted map.

The exported ZIP archive contains:

| File | Description |
|---|---|
| `map_2d.png` | Top-down map visualization |
| `map_3d.png` | High-resolution 3D visualization |
| `map_3d.obj` | 3D model compatible with Blender |
| `map_3d.mtl` | Material definitions |
| `map_data.npz` | AI probabilities, occupied voxels, and explored areas |
| `map_info.json` | Environment dimensions, accuracy, hazards, exits, and routes |
| `README.txt` | Description of exported files |

### Photo to 3D Plan

Press `O` or select **PHOTO > 3D PLAN**.

Select an image or drag and drop it into the application.

The system generates:

- A reconstructed 3D environment.
- Detected hazards and exits.
- Ranked potential evacuation routes.
- Route directions and estimated distances.
- Fire proximity information.
- Exit detection status.

Routes are ranked from 1 to 3, with the first representing the safest estimated option according to the model.

---

## 🎮 Controls

| Key | Action |
|---|---|
| `TAB` | Toggle autopilot on/off |
| `W` / `S` | Move forward / backward |
| `A` / `D` | Turn left / right |
| `V` | Switch between environment and 3D map |
| `T` | Switch between robot map and actual room |
| `Q` / `E` | Rotate the 3D camera |
| `M` | Toggle AI map overlay |
| `N` | Generate a new room |
| `R` | Clear the map |
| `O` | Analyze a photo and generate a 3D plan |
| `Ctrl+D` | Download the map |
| `SPACE` | Pause / resume |
| `P` | Take a screenshot |
| `ESC` | Exit |

---

## ⚙️ System Architecture

| Module | Responsibility |
|---|---|
| `robomap/world.py` | Generates the 3D environment |
| `robomap/sonar.py` | Simulates the ultrasonic sensor |
| `robomap/echo_model.py` | Neural network for echo interpretation |
| `robomap/mapping.py` | Probabilistic 3D voxel mapping |
| `robomap/completion.py` | AI-based map completion |
| `robomap/explorer.py` | Autonomous navigation and exploration |
| `robomap/render3d.py` | 3D environment visualization |
| `robomap/rescue.py` | Image analysis and evacuation planning |
| `robomap/rescue_layer.py` | Rescue visualization and environment integration |

### Processing Pipeline

1. **Environment Generation:** Creates rooms containing boxes, cylinders, tables, shelves, and pillars.
2. **Ultrasonic Sensing:** Simulates a pan/tilt sensor with a 30° detection cone and 29 rays.
3. **Echo Interpretation:** An MLP neural network estimates obstacle-distance probability distributions.
4. **3D Mapping:** Builds a probabilistic voxel map using 10 cm cells and log-odds occupancy estimation.
5. **AI Map Completion:** Predicts obstacles in unexplored regions.
6. **Autonomous Navigation:** Uses frontier-based exploration, path planning, collision memory, and obstacle avoidance.
7. **3D Visualization:** Displays the reconstructed environment with obstacle heights.
8. **Emergency Assistance:** Analyzes images, identifies hazards, reconstructs environments, and calculates potential evacuation routes.

---

## 📊 Experimental Results

Results obtained in previously unseen simulated rooms:

| Metric | AI-Based Approach | Reference Method |
|---|---|---|
| Mean ultrasonic distance error | 26 cm | 38 cm |
| Overall map accuracy | 91.5% | 80.8% |
| Accuracy in unexplored areas | 85% | 69% |

### Autonomous Navigation Performance

At a maximum simulated speed of 72 cm/s:

- Approximately 97–99% of floor area explored in most tested rooms within two minutes.
- 0–1 recorded collisions in the reported tests.
- Improved movement stability through gradual acceleration and braking.
- Pure-pursuit path following.

### Smoother Robot Movement (v3.2)

Across six simulated rooms, each tested for two minutes, the movement system achieved approximately 28 stops instead of around 300, with zero wall collisions in the reported tests.

---

## 🧭 How Emergency Rescue Mode Works

### 1. Image Analysis

Claude Vision or the offline image-analysis system processes images and extracts structured environmental information.

### 2. Environment Reconstruction

The system estimates:

- Room dimensions.
- Furniture and obstacles.
- Doors, windows, and possible exits.
- Fire and smoke locations.
- Hazard severity and danger radius.
- Possible locations of people.

### 3. Danger Map Generation

The reconstructed environment is converted into a grid.

Each cell receives a danger cost based on detected hazards.

Severe hazards, such as fire and structural collapse, block their central danger zones.

### 4. Evacuation Route Planning

Dijkstra's algorithm calculates potential routes from each person's estimated position to available exits.

Routes are evaluated using:

- Distance.
- Hazard proximity.
- Fire and smoke exposure.
- Exit availability.
- Estimated environmental safety.

### 5. Dynamic Route Updates

During simulation, routes are recalculated every second using the map reconstructed by the robot.

The robot avoids designated fire zones.

---

## 📁 Rescue Analysis Outputs

Analysis results are saved in the `rescue_out/` directory.

| File | Description |
|---|---|
| `report.html` | Complete interactive analysis report |
| `plan.png` | Top-down visualization of hazards, exits, and routes |
| `photo_N.png` | Original images annotated with detected hazards and exits |
| `scene.json` | Structured environment data |

---

## ⚠️ Limitations and Future Development

RoboMap AI is currently a simulation-based research prototype.

The ultrasonic sensor, robot movement, and mapping pipeline are simulated rather than physically implemented.

### Future Improvements

- Develop a physical robot prototype using ESP32 or Arduino.
- Integrate real ultrasonic sensors.
- Improve local detection of doors, stairs, and architectural elements.
- Use multiple images for better depth estimation and 3D reconstruction.
- Support multi-floor environments.
- Implement stair-based evacuation planning.
- Test the system in more realistic environments.

### Important Safety Disclaimer

> **Evacuation routes are experimental AI-generated suggestions.**
> They must be verified by qualified emergency professionals and must never replace official emergency instructions or emergency-service guidance.

---

## 🛠️ Technologies Used

- Python
- NumPy
- scikit-learn
- Neural Networks (MLP)
- Ultrasonic Sensor Simulation
- Probabilistic Occupancy Mapping
- 3D Voxel Reconstruction
- Dijkstra's Algorithm
- Autonomous Navigation
- Claude Vision API
- Computer Vision
- 3D Visualization

---

## 👨‍💻 Author

**RoboMap AI**

GitHub Repository: https://github.com/slhdin10/RoboMap-AI

## ⭐ Support

If you find RoboMap AI interesting, consider giving the repository a ⭐ on GitHub!

Contributions, suggestions, and feedback are welcome.

---

**RoboMap AI — Exploring the Unknown. Mapping the Environment. Supporting Safer Evacuation.**
