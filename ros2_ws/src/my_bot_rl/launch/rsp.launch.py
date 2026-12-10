import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
import xacro


def _launch_setup(context, *args, **kwargs):
    use_sim_time = LaunchConfiguration('use_sim_time')
    mappings = {name: LaunchConfiguration(name).perform(context)
                for name in ('enable_chase_cam', 'enable_depth_camera', 'enable_stereo', 'enable_stereo_gt')}

    pkg_path = get_package_share_directory('my_bot_rl')
    xacro_file = os.path.join(pkg_path, 'description', 'robot.urdf.xacro')
    robot_description_config = xacro.process_file(xacro_file, mappings=mappings).toxml()

    node_robot_state_publisher = Node(
        package='robot_state_publisher',
        executable='robot_state_publisher',
        output='screen',
        parameters=[{
            'robot_description': robot_description_config,
            'use_sim_time': use_sim_time,
        }],
    )
    return [node_robot_state_publisher]


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument('use_sim_time', default_value='true'),
        DeclareLaunchArgument('enable_chase_cam', default_value='false'),
        DeclareLaunchArgument('enable_depth_camera', default_value='true'),   # v2 policy input
        DeclareLaunchArgument('enable_stereo', default_value='false'),        # v3 stereo pair
        DeclareLaunchArgument('enable_stereo_gt', default_value='false'),     # ground-truth depth beside the left camera
        OpaqueFunction(function=_launch_setup),
    ])
