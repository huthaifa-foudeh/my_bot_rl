"""
High-speed training launch file for ros2_gazebo_v2 (96-Token Memory Actor + 3-Head 48-D Twin Critic).
Launches Gazebo with terrain_fast.sdf (30m x 18m), spawns the 256-ray Ackermann car, bridges sensors
including /joint_states, runs train.py on the RTX 3070, and opens live_monitor.py instead of depth_viewer.py.
"""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (
    DeclareLaunchArgument,
    IncludeLaunchDescription,
    RegisterEventHandler,
    SetEnvironmentVariable,
    Shutdown,
)
from launch.conditions import IfCondition, UnlessCondition
from launch.event_handlers import OnProcessExit
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    package_name = 'my_bot_rl'
    pkg_share = get_package_share_directory(package_name)
    world_file_path = os.path.join(pkg_share, 'worlds', 'terrain_fast.sdf')

    warmup_eps = LaunchConfiguration('warmup_episodes')
    bc_updates = LaunchConfiguration('bc_updates')
    td3_eps = LaunchConfiguration('td3_episodes')
    max_wall_sec = LaunchConfiguration('max_wall_sec')
    gui = LaunchConfiguration('gui')
    launch_monitor = LaunchConfiguration('launch_monitor')

    egl_env = SetEnvironmentVariable(
        name='__EGL_VENDOR_LIBRARY_DIRS',
        value=os.environ.get('__EGL_VENDOR_LIBRARY_DIRS', '/usr/share/glvnd/egl_vendor.d'),
    )
    py_env = SetEnvironmentVariable(
        name='PYTHONPATH',
        value=os.environ.get('PYTHONPATH', ''),
    )

    rsp = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(os.path.join(pkg_share, 'launch', 'rsp.launch.py')),
        launch_arguments={'use_sim_time': 'true', 'enable_chase_cam': 'true'}.items(),
    )

    gazebo_headless = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(get_package_share_directory('ros_gz_sim'), 'launch', 'gz_sim.launch.py')
        ),
        condition=UnlessCondition(gui),
        launch_arguments={'gz_args': f'-r -s {world_file_path}'}.items(),
    )

    gazebo_gui = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(get_package_share_directory('ros_gz_sim'), 'launch', 'gz_sim.launch.py')
        ),
        condition=IfCondition(gui),
        launch_arguments={'gz_args': f'-r {world_file_path}'}.items(),
    )

    spawn_entity = Node(
        package='ros_gz_sim',
        executable='create',
        arguments=[
            '-topic', 'robot_description',
            '-name', 'my_bot',
            '-x', '-5.00',
            '-y', '-5.00',
            '-z', '0.15',
        ],
        output='screen',
    )

    bridge = Node(
        package='ros_gz_bridge',
        executable='parameter_bridge',
        arguments=[
            '/cmd_vel@geometry_msgs/msg/Twist]gz.msgs.Twist',
            '/scan@sensor_msgs/msg/LaserScan[gz.msgs.LaserScan',
            '/depth_camera@sensor_msgs/msg/Image[gz.msgs.Image',
            '/chase_depth_camera@sensor_msgs/msg/Image[gz.msgs.Image',
            '/imu@sensor_msgs/msg/Imu[gz.msgs.IMU',
            '/clock@rosgraph_msgs/msg/Clock[gz.msgs.Clock',
            '/model/my_bot/pose@geometry_msgs/msg/Pose[gz.msgs.Pose',
            '/world/obstacle_course/dynamic_pose/info@tf2_msgs/msg/TFMessage[gz.msgs.Pose_V',
            '/world/obstacle_course/model/my_bot/joint_state@sensor_msgs/msg/JointState[gz.msgs.Model',
        ],
        remappings=[
            ('/model/my_bot/pose', '/sim/robot_pose'),
            ('/world/obstacle_course/dynamic_pose/info', '/sim/ground_truth_poses'),
            ('/world/obstacle_course/model/my_bot/joint_state', '/joint_states'),
        ],
        output='screen',
    )

    trainer = Node(
        package=package_name,
        executable='train.py',
        name='td3_trainer',
        arguments=[
            '--warmup-episodes', warmup_eps,
            '--bc-updates', bc_updates,
            '--td3-episodes', td3_eps,
            '--max-wall-sec', max_wall_sec,
        ],
        output='screen',
    )

    live_monitor = Node(
        package=package_name,
        executable='live_monitor.py',
        name='live_monitor',
        condition=IfCondition(launch_monitor),
        output='screen',
    )

    shutdown_on_trainer_exit = RegisterEventHandler(
        OnProcessExit(
            target_action=trainer,
            on_exit=[Shutdown(reason='Master w0 trainer cycle completed; recycling Gazebo to free MeshManager RAM')],
        )
    )

    return LaunchDescription([
        DeclareLaunchArgument('warmup_episodes', default_value='10'),
        DeclareLaunchArgument('bc_updates', default_value='600'),
        DeclareLaunchArgument('td3_episodes', default_value='5000'),
        DeclareLaunchArgument('max_wall_sec', default_value='10650'),
        DeclareLaunchArgument('gui', default_value='false'),
        DeclareLaunchArgument('launch_monitor', default_value='true'),
        egl_env,
        py_env,
        rsp,
        gazebo_headless,
        gazebo_gui,
        spawn_entity,
        bridge,
        trainer,
        live_monitor,
        shutdown_on_trainer_exit,
    ])
