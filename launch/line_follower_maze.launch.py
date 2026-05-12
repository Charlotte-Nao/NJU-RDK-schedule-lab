import os

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch.launch_description_sources import PythonLaunchDescriptionSource
from ament_index_python import get_package_share_directory


def generate_launch_description():
    package_share_dir = get_package_share_directory('line_follower_aliyun')
    default_params_file = os.path.join(package_share_dir, 'config', 'line_follower_maze.yaml')

    params_file_arg = DeclareLaunchArgument(
        'params_file',
        default_value=default_params_file,
        description='ROS2 参数 YAML 文件路径'
    )

    line_follower_aliyun_node = Node(
        package='line_follower_aliyun',
        executable='line_follower_maze',
        output='screen',
        emulate_tty=True,
        parameters=[LaunchConfiguration('params_file')]
    )

    robot_base_node = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(
                get_package_share_directory('originbot_bringup'),
                'launch/originbot.launch.py'))
    )

    usb_camera_node = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(
                get_package_share_directory('line_follower_aliyun'),
                'launch/usb_cam_web.launch.py'))
    )

    return LaunchDescription([
        params_file_arg,
        line_follower_aliyun_node,
        usb_camera_node,
        robot_base_node
    ])
