from glob import glob
from setuptools import setup

setup(
    name="blindspot_collision",
    version="0.1.0",
    packages=["blindspot"],
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/blindspot_collision"]),
        ("share/blindspot_collision", ["package.xml"]),
        ("share/blindspot_collision/launch", glob("launch/*.launch.py")),
        ("share/blindspot_collision/config", glob("config/*.json")),
    ],
    install_requires=[],
    python_requires=">=3.10",
    maintainer="Durgesh Tiwari",
    maintainer_email="61361185+durgeshtiw98@users.noreply.github.com",
    description="Sidewatch: C++/Python blind-spot TTC simulation and ROS 2 adapters",
    entry_points={"console_scripts": [
        "blindspot_camera = blindspot.ros_nodes:camera_main",
        "blindspot_fusion = blindspot.ros_nodes:fusion_main",
        "blindspot_replay = blindspot.replay:main",
        "blindspot_calibrate = blindspot.calibrate:main",
    ]},
)
