# Sidewatch ROS 2 adapters

## ROS 2 camera path

Target environment: ROS 2 Jazzy on Ubuntu 24.04. Follow the [official installation guide](https://github.com/ros2/ros2_documentation/blob/jazzy/source/Installation/Ubuntu-Install-Debs.rst), then install this package in a ROS workspace. The package follows the documented [Python node](https://github.com/ros2/ros2_documentation/blob/jazzy/source/Tutorials/Beginner-Client-Libraries/Writing-A-Simple-Py-Publisher-And-Subscriber.rst) and [launch packaging](https://github.com/ros2/ros2_documentation/blob/jazzy/source/Tutorials/Intermediate/Launch/Launch-system.rst) conventions.

With this repository at `~/ros2_ws/src/blindspot_collision`, in a ROS-enabled shell:

```bash
source /opt/ros/jazzy/setup.bash
sudo apt install python3-colcon-common-extensions ros-jazzy-cv-bridge ros-jazzy-rosbag2-py ros-jazzy-rosbag2-storage-mcap
cd ~/ros2_ws
python3 -m venv --system-site-packages .venv
source .venv/bin/activate
touch .venv/COLCON_IGNORE
python3 -m pip install -r src/blindspot_collision/requirements-camera.txt
python3 -m pip install -r src/blindspot_collision/requirements-build.txt
python3 -m pip install colcon-common-extensions
colcon build --symlink-install --packages-select blindspot_collision
source install/setup.bash
```

Install and invoke `colcon` from the active virtual environment so generated entry points use the interpreter containing the optional detector dependencies. Keep that environment active in each terminal. Supply your own local detector checkpoint and measured calibration. The code requires an existing `.pt` checkpoint. Dependency/model licensing and target hardware latency must be assessed before deployment. The optional detector uses [Ultralytics' Python detection interface](https://github.com/ultralytics/ultralytics/blob/main/docs/en/usage/python.md).

```bash
ros2 launch blindspot_collision pipeline.launch.py weights:=/absolute/path/detector.pt calibration:=/absolute/path/camera-calibration.json config:=/absolute/path/pipeline.json
```

| Topic | Type | Purpose |
|---|---|---|
| `/camera/image_raw` | `sensor_msgs/msg/Image` | Rectified camera input |
| `/vehicle/odometry` | `nav_msgs/msg/Odometry` | Pose, heading, signed speed |
| `/blindspot/detections` | `std_msgs/msg/String` | Timestamped JSON camera detections in `base_link` |
| `/blindspot/warnings` | `std_msgs/msg/String` | Timestamped JSON object tracks, TTC and severity |
| `/lidar/centres` | `std_msgs/msg/String` | Optional `{"timestamp": 1.0, "points": [[10.2, 0.5]]}` |

LiDAR input is a preprocessed ground-plane list in `base_link`, with extrinsics and time registration handled upstream. Centres are used only if their timestamp equals the camera timestamp within one microsecond; otherwise camera ranging is retained. Spatial gating and weighted fusion associate each centre at most once; unmatched camera detections still work. This adapter does not turn raw `PointCloud2` into object centres. Live warning latency, ROS QoS behavior under load, and model inference throughput require testing on the intended hardware.
