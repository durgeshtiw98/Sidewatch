from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    defaults = {"weights": "", "calibration": "", "config": "", "device": "cpu",
                "image_topic": "/camera/image_raw", "ego_topic": "/vehicle/odometry",
                "lidar_topic": "/lidar/centres", "base_frame": "base_link", "world_frame": "odom",
                "use_sim_time": "false", "backend": "python", "algorithm": "footprint"}
    declarations = [DeclareLaunchArgument(name, default_value=value) for name, value in defaults.items()]
    sim_time = ParameterValue(LaunchConfiguration("use_sim_time"), value_type=bool)
    def parameters(names):
        return [{**{name: LaunchConfiguration(name) for name in names}, "use_sim_time": sim_time}]
    return LaunchDescription(declarations+[
        Node(package="blindspot_collision", executable="blindspot_camera", output="screen",
             parameters=parameters(("weights", "calibration", "device", "image_topic", "config"))),
        Node(package="blindspot_collision", executable="blindspot_fusion", output="screen",
             parameters=parameters(("config", "ego_topic", "lidar_topic", "base_frame", "world_frame", "backend", "algorithm"))),
    ])
