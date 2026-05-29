from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    pkg = FindPackageShare('human_tracking_depth')

    default_params = PathJoinSubstitution([pkg, 'config', 'params.yaml'])

    return LaunchDescription([
        DeclareLaunchArgument('params_file',
                              default_value=default_params,
                              description='Path to parameter YAML'),
        DeclareLaunchArgument('image_topic',
                              default_value='/camera/camera/color/image_raw',
                              description='Input RGB image topic'),
        DeclareLaunchArgument('pointcloud_topic',
                              default_value='/livox/lidar',
                              description='Input PointCloud2 topic'),

        Node(
            package='human_tracking_depth',
            executable='human_tracking_depth_node',
            name='human_tracking_depth_node',
            output='screen',
            parameters=[
                LaunchConfiguration('params_file'),
                {
                    'image_topic':      LaunchConfiguration('image_topic'),
                    'pointcloud_topic': LaunchConfiguration('pointcloud_topic'),
                },
            ],
        ),
    ])
