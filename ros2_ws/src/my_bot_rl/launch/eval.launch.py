"""
Phase 8: Live Evaluation & Deployment Launch File.
Launches Gazebo (GUI by default, or headless:=true), the standalone 128x128 exponential
grayscale depth viewer, the 3D Perlin-noise terrain manager, and the trained 80-token
RecedingHorizonPolicyNode running on the RTX 3070.
"""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, SetEnvironmentVariable
from launch.conditions import IfCondition, UnlessCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from my_bot_rl.paths import CKPT_DIR


def generate_launch_description():
    package_name = 'my_bot_rl'
    pkg_share = get_package_share_directory(package_name)
    world_file_path = os.path.join(pkg_share, 'worlds', 'terrain_base.sdf')

    headless = LaunchConfiguration('headless')
    ckpt_path = LaunchConfiguration('ckpt_path')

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

    gazebo_gui = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(get_package_share_directory('ros_gz_sim'), 'launch', 'gz_sim.launch.py')
        ),
        condition=UnlessCondition(headless),
        launch_arguments={'gz_args': f'-r {world_file_path}'}.items(),
    )

    gazebo_headless = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(get_package_share_directory('ros_gz_sim'), 'launch', 'gz_sim.launch.py')
        ),
        condition=IfCondition(headless),
        launch_arguments={'gz_args': f'-r -s {world_file_path}'}.items(),
    )

    spawn_entity = Node(
        package='ros_gz_sim',
        executable='create',
        arguments=[
            '-topic', 'robot_description',
            '-name', 'my_bot',
            '-x', '-7.5',
            '-y', '-3.8',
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
            '/imu@sensor_msgs/msg/Imu[gz.msgs.IMU',
            '/clock@rosgraph_msgs/msg/Clock[gz.msgs.Clock',
            '/model/my_bot/pose@geometry_msgs/msg/Pose[gz.msgs.Pose',
            '/world/obstacle_course/dynamic_pose/info@tf2_msgs/msg/TFMessage[gz.msgs.Pose_V',
        ],
        remappings=[
            ('/model/my_bot/pose', '/sim/robot_pose'),
            ('/world/obstacle_course/dynamic_pose/info', '/sim/ground_truth_poses'),
        ],
        output='screen',
    )

    perlin_manager = Node(
        package=package_name,
        executable='perlin_course_manager.py',
        parameters=[{'use_sim_time': True}],
        name='perlin_course_manager',
        output='screen',
    )

    policy_node = Node(
        package=package_name,
        executable='policy_node.py',
        parameters=[{'use_sim_time': True, 'ckpt_path': ckpt_path}],
        name='receding_horizon_policy_node',
        output='screen',
    )

    depth_viewer = Node(
        package=package_name,
        executable='depth_viewer.py',
        name='depth_viewer',
        condition=UnlessCondition(headless),
        output='screen',
    )

    return LaunchDescription([
        DeclareLaunchArgument('headless', default_value='false'),
        DeclareLaunchArgument(
            'ckpt_path',
            default_value=os.path.join(CKPT_DIR, "flagship_actor.pt"),
        ),
        egl_env,
        py_env,
        rsp,
        gazebo_gui,
        gazebo_headless,
        spawn_entity,
        bridge,
        perlin_manager,
        policy_node,
        depth_viewer,
    ])
