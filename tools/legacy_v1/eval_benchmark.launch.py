"""
Real-Time 5-Phase Flagship Evaluation Launch File.
Launches Gazebo GUI (terrain_base.sdf, real_time_factor=1.0), Live Depth Camera Viewer,
Live Sensor Monitor Tool (visualize_sensors.py), and eval_flagship_phases.py
(5 unseen Perlin terrains x Phases 1..5 = 25 real-time episodes) using flagship_actor.pt.
"""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (
    DeclareLaunchArgument,
    ExecuteProcess,
    IncludeLaunchDescription,
    RegisterEventHandler,
    Shutdown,
)
from launch.event_handlers import OnProcessExit
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from my_bot_rl.paths import CKPT_DIR


def generate_launch_description():
    package_name = "my_bot_rl"
    pkg_share = get_package_share_directory(package_name)
    world_file_path = os.path.join(pkg_share, "worlds", "terrain_base.sdf")

    here = os.path.dirname(os.path.abspath(__file__))
    default_monitor = os.path.join(here, "..", "monitoring", "visualize_sensors.py")
    default_eval = os.path.abspath(
        os.path.join(here, "..", "..", "ros2_ws", "src", "my_bot_rl", "scripts", "eval_flagship_phases.py")
    )
    default_ckpt = os.environ.get("MY_BOT_RL_CKPT_DIR") and os.path.join(os.environ["MY_BOT_RL_CKPT_DIR"], "flagship_actor.pt") or os.path.abspath(
        os.path.join(here, "..", "..", "ros2_ws", "src", "my_bot_rl", "checkpoints", "flagship_actor.pt")
    )

    ckpt_arg = LaunchConfiguration("ckpt")
    trials_arg = LaunchConfiguration("trials_per_phase")

    rsp = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(os.path.join(pkg_share, "launch", "rsp.launch.py")),
        launch_arguments={"use_sim_time": "true"}.items(),
    )

    gazebo_gui = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(get_package_share_directory("ros_gz_sim"), "launch", "gz_sim.launch.py")
        ),
        launch_arguments={"gz_args": f"-r {world_file_path}"}.items(),
    )

    spawn_entity = Node(
        package="ros_gz_sim",
        executable="create",
        arguments=[
            "-topic", "robot_description",
            "-name", "my_bot",
            "-x", "-7.5",
            "-y", "-3.8",
            "-z", "0.15",
        ],
        output="screen",
    )

    bridge = Node(
        package="ros_gz_bridge",
        executable="parameter_bridge",
        arguments=[
            "/cmd_vel@geometry_msgs/msg/Twist]gz.msgs.Twist",
            "/scan@sensor_msgs/msg/LaserScan[gz.msgs.LaserScan",
            "/depth_camera@sensor_msgs/msg/Image[gz.msgs.Image",
            "/imu@sensor_msgs/msg/Imu[gz.msgs.IMU",
            "/clock@rosgraph_msgs/msg/Clock[gz.msgs.Clock",
            "/model/my_bot/pose@geometry_msgs/msg/Pose[gz.msgs.Pose",
            "/world/obstacle_course/dynamic_pose/info@tf2_msgs/msg/TFMessage[gz.msgs.Pose_V",
        ],
        remappings=[
            ("/model/my_bot/pose", "/sim/robot_pose"),
            ("/world/obstacle_course/dynamic_pose/info", "/sim/ground_truth_poses"),
        ],
        output="screen",
    )

    depth_viewer = Node(
        package=package_name,
        executable="depth_viewer.py",
        name="depth_viewer",
        output="screen",
    )

    sensor_monitor = ExecuteProcess(
        cmd=["python3", default_monitor],
        output="screen",
    )

    eval_runner = ExecuteProcess(
        cmd=[
            "python3",
            default_eval,
            "--ckpt", ckpt_arg,
            "--trials-per-phase", trials_arg,
            "--max-steps", "140",
            "--pause-between-sec", "1.5",
        ],
        output="screen",
    )

    shutdown_on_done = RegisterEventHandler(
        OnProcessExit(
            target_action=eval_runner,
            on_exit=[Shutdown(reason="5-phase flagship benchmark completed")],
        )
    )

    return LaunchDescription([
        DeclareLaunchArgument("ckpt", default_value=default_ckpt),
        DeclareLaunchArgument("trials_per_phase", default_value="5"),
        rsp,
        gazebo_gui,
        spawn_entity,
        bridge,
        depth_viewer,
        sensor_monitor,
        eval_runner,
        shutdown_on_done,
    ])
