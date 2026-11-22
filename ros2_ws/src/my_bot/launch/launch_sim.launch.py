import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch_ros.actions import Node


def generate_launch_description():

    package_name = 'my_bot'

    rsp = IncludeLaunchDescription(
        PythonLaunchDescriptionSource([os.path.join(
            get_package_share_directory(
                package_name), 'launch', 'rsp.launch.py'
        )]), launch_arguments={'use_sim_time': 'true'}.items()
    )

    # --- FIX START ---
    # 1. Define the exact path to your world file
    world_file_path = os.path.join(
        get_package_share_directory(package_name), 'worlds', 'empty.sdf'
    )

    # Include the Gazebo launch file, provided by the ros_gz_sim package
    # 2. Inject the world_file_path into the gz_args string
    gazebo = IncludeLaunchDescription(
        PythonLaunchDescriptionSource([os.path.join(
            get_package_share_directory('ros_gz_sim'), 'launch', 'gz_sim.launch.py')]),
        launch_arguments={
            'gz_args': f'-r {world_file_path} --render-engine ogre'
        }.items()
    )
    # --- FIX END ---

    # Run the spawner node from the ros_gz_sim package.
    spawn_entity = Node(package='ros_gz_sim', executable='create',
                        arguments=['-topic', 'robot_description',
                                   '-name', 'my_bot',
                                   '-z', '0.5'],
                        output='screen')

    # To make gazebo and ros talk(for new version)
   # To make gazebo and ros talk (Jazzy version)
    bridge = Node(
        package='ros_gz_bridge',
        executable='parameter_bridge',
        arguments=[
            # Velocity and TF
            '/cmd_vel@geometry_msgs/msg/Twist@gz.msgs.Twist',
            '/model/my_bot/tf@tf2_msgs/msg/TFMessage[gz.msgs.Pose_V',
            '/model/my_bot/odometry@nav_msgs/msg/Odometry[gz.msgs.Odometry',

            # Sensors & State
            '/scan@sensor_msgs/msg/LaserScan[gz.msgs.LaserScan',
            '/world/default/model/my_bot/joint_state@sensor_msgs/msg/JointState[gz.msgs.Model',
            '/imu@sensor_msgs/msg/Imu[gz.msgs.IMU',
            '/clock@rosgraph_msgs/msg/Clock[gz.msgs.Clock',
            '/camera/image_raw@sensor_msgs/msg/Image[gz.msgs.Image',
            '/camera/camera_info@sensor_msgs/msg/CameraInfo[gz.msgs.CameraInfo',
            '/overhead_camera/image@sensor_msgs/msg/Image[gz.msgs.Image',
        ],
        remappings=[
            # Translate Gazebo's long joint state name to standard ROS /joint_states
            ('/world/default/model/my_bot/joint_state', '/joint_states'),
            # Translate Gazebo's TF name to standard ROS /tf
            ('/model/my_bot/tf', '/tf'),
            # Translate Odometry
            ('/model/my_bot/odometry', '/odom'),
        ],
        output='screen'
    )
    # The Image Compressor Node
    # The Image Compressor Node
    compressor_node = Node(
        package='image_transport',
        executable='republish',
        arguments=['raw', 'compressed'],
        remappings=[
            ('in', '/camera/image_raw'),
            ('out', '/camera/image_raw'),  # <--- Changed this line!
        ],
        output='screen'
    )

    # Launch them all!
    return LaunchDescription([
        rsp,
        gazebo,
        spawn_entity,
        bridge,
        compressor_node,
    ])
