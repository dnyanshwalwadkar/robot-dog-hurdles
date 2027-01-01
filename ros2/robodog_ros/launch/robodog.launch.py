"""The whole stack: simulated dog, SLAM Toolbox, Nav2, and optionally RViz and the explorer.

ros2 launch robodog_ros robodog.launch.py                       then set goals with "2D Goal Pose"
in RViz
ros2 launch robodog_ros robodog.launch.py explore:=true rviz:=false
ros2 launch robodog_ros robodog.launch.py brain:=cpp        the walking brain in its own C++ node"""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration as C
from launch.substitutions import PythonExpression
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    here = get_package_share_directory("robodog_ros")
    f = lambda *p: os.path.join(here, *p)
    sim = {"use_sim_time": True}
    return LaunchDescription(
        [
            DeclareLaunchArgument(k, default_value=v)
            for k, v in dict(
                maze="4",
                seed="1",
                speed="1.0",
                camera="false",
                rviz="true",
                explore="false",
                brain="python",
            ).items()
        ]
        + [
            Node(
                package="robodog_ros",
                executable="dog",
                output="screen",
                parameters=[
                    {
                        "maze": C("maze"),
                        "seed": C("seed"),
                        "speed": C("speed"),
                        "camera": C("camera"),
                        "brain": C("brain"),
                    }
                ],
            ),
            Node(
                package="robodog_brain",
                executable="brain",
                output="screen",
                parameters=[
                    sim,
                    {"weights": [FindPackageShare("robodog_brain"), "/weights/steer.bin"]},
                ],
                condition=IfCondition(PythonExpression(["'", C("brain"), "' == 'cpp'"])),
            ),
            Node(
                package="robot_state_publisher",
                executable="robot_state_publisher",
                parameters=[sim, {"robot_description": open(f("urdf", "go2.urdf")).read()}],
            ),
            IncludeLaunchDescription(
                PythonLaunchDescriptionSource(
                    os.path.join(
                        get_package_share_directory("slam_toolbox"),
                        "launch",
                        "online_async_launch.py",
                    )
                ),
                launch_arguments={
                    "use_sim_time": "true",
                    "slam_params_file": f("config", "slam.yaml"),
                }.items(),
            ),
            IncludeLaunchDescription(
                PythonLaunchDescriptionSource(
                    os.path.join(
                        get_package_share_directory("nav2_bringup"),
                        "launch",
                        "navigation_launch.py",
                    )
                ),
                launch_arguments={
                    "use_sim_time": "true",
                    "params_file": f("config", "nav2.yaml"),
                }.items(),
            ),
            Node(
                package="robodog_ros",
                executable="explore",
                output="screen",
                parameters=[sim],
                condition=IfCondition(C("explore")),
            ),
            Node(
                package="rviz2",
                executable="rviz2",
                arguments=["-d", f("config", "robodog.rviz")],
                parameters=[sim],
                condition=IfCondition(C("rviz")),
            ),
        ]
    )
