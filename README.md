# StrataCobot (e-Yantra 2026–27) — Team 4178

Autonomous multi-robot manipulation and navigation workspace for **e-Yantra Robotics Competition (eYRC 2026–27) — StrataCobot (SC)** built with **ROS 2 Jazzy**, **Gazebo Harmonic**, and **Ubuntu 24.04**.

The system coordinates a **UR7e 6-DOF robotic arm** (RealSense RGB-D perception + magnetic end-effector) and an **eBot differential-drive mobile robot** (2D LiDAR + occupancy-grid A* planning + pure-pursuit control) to detect, sort, transport, and crush ores and ore packages.

---

## Repository Structure

```text
Satra-Cobot/                          # Clone into ~/ros2_ws/src
├── README.md                         # Project documentation & run guide
├── requirements.sh                   # System & ROS 2 dependency installer
├── .gitignore                        # Excludes build/, install/, log/, and evaluator archives
│
├── algorithms/                       # Team 4178 ROS 2 solution package
│   ├── package.xml
│   ├── setup.cfg
│   ├── setup.py                      # Registers all Task 1A–3B executables & launch files
│   ├── boilerplate/                  # Official starter templates
│   │   ├── task1a_boilerplate.py
│   │   ├── task1b_boilerplate.py
│   │   ├── task1c_boilerplate.py
│   │   └── task2b_boilerplate.py
│   ├── launch/                       # Multi-node launch files
│   │   ├── task3A_nodes.launch.py
│   │   └── task3B_nodes.launch.py
│   └── scripts/                      # Task-wise ROS 2 nodes
│       ├── task1a/
│       │   └── ore_detector.py
│       ├── task1b/
│       │   └── arm_waypoints.py
│       ├── task1c/
│       │   └── path_follower.py
│       ├── task2a/
│       │   ├── task2A_perception.py
│       │   └── task2A_manipulation.py
│       ├── task2b/
│       │   ├── task2B_planning.py
│       │   └── task2B_navigation.py
│       ├── task3a/
│       │   ├── task3A_perception.py
│       │   ├── task3A_manipulation.py
│       │   ├── task3A_planning.py
│       │   └── task3A_navigation.py
│       └── task3b/                   # Noise-robust & off-map obstacle-aware nodes
│           ├── task3B_perception.py
│           ├── task3B_manipulation.py
│           ├── task3B_planning.py
│           └── task3B_navigation.py
│
├── eyantra_kepler_colony/            # Official Gazebo Harmonic worlds, models & arena launch files
├── ebot_description/                 # eBot URDF/Xacro, meshes & DiffDrive Gazebo config
└── ur_description/                   # UR7e URDF/Xacro, meshes, magnet & arm controller
```

---

## 1. Setup & Build

Requires **Ubuntu 24.04** and **ROS 2 Jazzy**.

```bash
mkdir -p ~/ros2_ws/src
cd ~/ros2_ws/src
git clone https://github.com/GOHIT11/Satra-Cobot.git .

./requirements.sh
cd ~/ros2_ws
source /opt/ros/jazzy/setup.bash
colcon build
source install/setup.bash
```

Verify installed executables:

```bash
ros2 pkg executables algorithms
```

---

## 2. Running the Simulations

Always source ROS 2 and the workspace in each terminal:

```bash
source /opt/ros/jazzy/setup.bash
source ~/ros2_ws/install/setup.bash
```

### Task 3A (Full Coordinated Mission)

**Terminal 1 — Launch Gazebo World:**
```bash
ros2 launch eyantra_kepler_colony task3a.launch.py
```

**Terminal 2 — Run All Task 3A Nodes:**
```bash
ros2 launch algorithms task3A_nodes.launch.py
```

### Task 3B (Noisy Sensors & Off-Map Obstacles)

**Terminal 1 — Launch Gazebo World:**
```bash
ros2 launch eyantra_kepler_colony task3b.launch.py
```

**Terminal 2 — Run All Task 3B Nodes:**
```bash
ros2 launch algorithms task3B_nodes.launch.py
```

### Running Earlier Subtasks Individually

| Task | Description | Nodes (`ros2 run algorithms <name>`) |
|---|---|---|
| **1A** | Conveyor ore HSV + depth TF detection | `ore_detector.py` |
| **1B** | UR7e joint-velocity waypoint control | `arm_waypoints.py` |
| **1C** | eBot waypoint path follower | `path_follower.py` |
| **2A** | Autonomous ore detection & container sorting | `task2A_perception.py`, `task2A_manipulation.py` |
| **2B** | Occupancy-grid A* planning & navigation | `task2B_planning.py`, `task2B_navigation.py` |
| **3A** | Full arm + eBot ore sorting & package handover | `task3A_perception.py`, `task3A_manipulation.py`, `task3A_planning.py`, `task3A_navigation.py` |
| **3B** | Task 3A under sensor noise & map mismatch | `task3B_perception.py`, `task3B_manipulation.py`, `task3B_planning.py`, `task3B_navigation.py` |

---

## 3. Notes

- Rebuild with `colcon build --packages-select algorithms` and re-source `install/setup.bash` after modifying any script.
- The `ur_description` package is adapted from the upstream Universal Robots ROS 2 description; see `ur_description/LICENSE`.
