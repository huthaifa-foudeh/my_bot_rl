"""
Headless Parallel Rollout Collector Worker Launch File (ros2_gazebo_v2 — 30m x 18m, /joint_states bridged).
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
from launch.event_handlers import OnProcessExit
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    package_name = 'my_bot_rl'
    pkg_share = get_package_share_directory(package_name)
    world_file_path = os.path.join(pkg_share, 'worlds', 'terrain_fast.sdf')

    worker_id = LaunchConfiguration('worker_id')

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
        launch_arguments={'use_sim_time': 'true'}.items(),
    )

    gazebo_headless = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(get_package_share_directory('ros_gz_sim'), 'launch', 'gz_sim.launch.py')
        ),
        launch_arguments={'gz_args': f'-r -s {world_file_path}'}.items(),
    )

    spawn_entity = Node(
        package='ros_gz_sim',
        executable='create',
        arguments=['-topic', 'robot_description', '-name', 'my_bot', '-x', '-5.00', '-y', '-5.00', '-z', '0.15'],
        output='screen',
    )

    bridge = Node(
        package='ros_gz_bridge',
        executable='parameter_bridge',
        arguments=[
            '/cmd_vel@geometry_msgs/msg/Twist]gz.msgs.Twist',
            '/scan@sensor_msgs/msg/LaserScan[gz.msgs.LaserScan',
            '/depth_camera@sensor_msgs/msg/Image[gz.msgs.Image',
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

    collector = Node(
        package=package_name,
        executable='worker_collector.py',
        name='worker_collector',
        arguments=['--worker-id', worker_id, '--max-episodes', '5'],
        output='screen',
    )

    shutdown_on_collector_exit = RegisterEventHandler(
        OnProcessExit(
            target_action=collector,
            on_exit=[Shutdown(reason='Worker completed 6 episodes; recycling Gazebo to free MeshManager RAM')],
        )
    )

    return LaunchDescription([
        DeclareLaunchArgument('worker_id', default_value='1'),
        egl_env,
        py_env,
        rsp,
        gazebo_headless,
        spawn_entity,
        bridge,
        collector,
        shutdown_on_collector_exit,
    ])
