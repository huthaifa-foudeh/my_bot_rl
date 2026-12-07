"""
Headless Gazebo + robot + ROS bridge, like launch/worker.launch.py but without the rollout collector, so any
script can drive GazeboPerlinNavEnv (tools/native_maps/run_episode.py, evaluations, quick map checks).

    source environment/activate_rl.sh
    MY_BOT_RL_MAP_SOURCE=boxmaze ros2 launch tools/native_maps/sim_only.launch.py      # the env var is read by
    python3 tools/native_maps/run_episode.py --source boxmaze                          # the env process, not here
"""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import IncludeLaunchDescription, SetEnvironmentVariable
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch_ros.actions import Node


def generate_launch_description():
    pkg_share = get_package_share_directory('my_bot_rl')
    world_file_path = os.path.join(pkg_share, 'worlds', 'terrain_fast.sdf')

    egl_env = SetEnvironmentVariable(
        name='__EGL_VENDOR_LIBRARY_DIRS',
        value=os.environ.get('__EGL_VENDOR_LIBRARY_DIRS', '/usr/share/glvnd/egl_vendor.d'),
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
        # spawned outside every arena (the env teleports it to each episode's start)
        arguments=['-topic', 'robot_description', '-name', 'my_bot', '-x', '30.0', '-y', '30.0', '-z', '0.15'],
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
    return LaunchDescription([egl_env, rsp, gazebo_headless, spawn_entity, bridge])
