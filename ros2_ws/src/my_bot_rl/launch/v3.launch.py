"""
v3 (stereo) training launch: one headless Gazebo with the v3 world (ambient + fill light), the robot with the stereo
pair and no depth camera, the bridges, and either the learner (role:=learner -> train_v3.py) or a rollout worker
(role:=worker -> worker_v3.py). The node runs `episodes` episodes and exits, which shuts the launch down so the
caller (tools/training/run_parallel_training_v3.sh) can recycle Gazebo. MY_BOT_RL_V3=1 turns the course textures on.
"""

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (
    DeclareLaunchArgument,
    IncludeLaunchDescription,
    OpaqueFunction,
    RegisterEventHandler,
    SetEnvironmentVariable,
    Shutdown,
)
from launch.event_handlers import OnProcessExit
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

from my_bot_rl.terrain.lighting import make_v3_world


def _setup(context, *args, **kwargs):
    pkg_share = get_package_share_directory('my_bot_rl')
    role = LaunchConfiguration('role').perform(context)
    wid = LaunchConfiguration('worker_id').perform(context)
    episodes = LaunchConfiguration('episodes').perform(context)
    gui = LaunchConfiguration('gui').perform(context).lower() == 'true'
    chase = LaunchConfiguration('chase_cam').perform(context).lower()
    world = make_v3_world(os.path.join(pkg_share, 'worlds', 'terrain_fast.sdf'),
                          f'/tmp/my_bot_rl_v3/world_w{wid}.sdf')

    rsp = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(os.path.join(pkg_share, 'launch', 'rsp.launch.py')),
        launch_arguments={'use_sim_time': 'true', 'enable_chase_cam': chase, 'enable_depth_camera': 'false',
                          'enable_stereo': 'true', 'enable_stereo_gt': 'false'}.items(),
    )
    gazebo = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(get_package_share_directory('ros_gz_sim'), 'launch', 'gz_sim.launch.py')),
        launch_arguments={'gz_args': ('-r ' if gui else '-r -s ') + world}.items(),
    )
    spawn = Node(
        package='ros_gz_sim', executable='create', output='screen',
        arguments=['-topic', 'robot_description', '-name', 'my_bot', '-x', '-5.00', '-y', '-5.00', '-z', '0.15'],
    )
    topics = [
        '/cmd_vel@geometry_msgs/msg/Twist]gz.msgs.Twist',
        '/scan@sensor_msgs/msg/LaserScan[gz.msgs.LaserScan',
        '/stereo/left/image@sensor_msgs/msg/Image[gz.msgs.Image',
        '/stereo/right/image@sensor_msgs/msg/Image[gz.msgs.Image',
        '/imu@sensor_msgs/msg/Imu[gz.msgs.IMU',
        '/clock@rosgraph_msgs/msg/Clock[gz.msgs.Clock',
        '/model/my_bot/pose@geometry_msgs/msg/Pose[gz.msgs.Pose',
        '/world/obstacle_course/dynamic_pose/info@tf2_msgs/msg/TFMessage[gz.msgs.Pose_V',
        '/world/obstacle_course/model/my_bot/joint_state@sensor_msgs/msg/JointState[gz.msgs.Model',
    ]
    if chase == 'true':
        topics.append('/chase_depth_camera@sensor_msgs/msg/Image[gz.msgs.Image')
    bridge = Node(
        package='ros_gz_bridge', executable='parameter_bridge', output='screen', arguments=topics,
        remappings=[
            ('/model/my_bot/pose', '/sim/robot_pose'),
            ('/world/obstacle_course/dynamic_pose/info', '/sim/ground_truth_poses'),
            ('/world/obstacle_course/model/my_bot/joint_state', '/joint_states'),
        ],
    )
    if role == 'learner':
        proc = Node(package='my_bot_rl', executable='train_v3.py', name='v3_learner', output='screen',
                    arguments=['--episodes', episodes])
    else:
        proc = Node(package='my_bot_rl', executable='worker_v3.py', name=f'v3_worker_{wid}', output='screen',
                    arguments=['--worker-id', wid, '--max-episodes', episodes])
    stop = RegisterEventHandler(OnProcessExit(
        target_action=proc, on_exit=[Shutdown(reason=f'v3 {role} cycle finished; recycling Gazebo')]))
    return [rsp, gazebo, spawn, bridge, proc, stop]


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument('role', default_value='worker'),
        DeclareLaunchArgument('worker_id', default_value='1'),
        DeclareLaunchArgument('episodes', default_value='5'),
        DeclareLaunchArgument('gui', default_value='false'),
        DeclareLaunchArgument('chase_cam', default_value='false'),
        SetEnvironmentVariable(name='__EGL_VENDOR_LIBRARY_DIRS',
                               value=os.environ.get('__EGL_VENDOR_LIBRARY_DIRS', '/usr/share/glvnd/egl_vendor.d')),
        SetEnvironmentVariable(name='PYTHONPATH', value=os.environ.get('PYTHONPATH', '')),
        SetEnvironmentVariable(name='MY_BOT_RL_V3', value='1'),
        OpaqueFunction(function=_setup),
    ])
