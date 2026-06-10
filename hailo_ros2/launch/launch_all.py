from launch import LaunchDescription
from launch_ros.actions import Node

def generate_launch_description():
    return LaunchDescription([

        Node(
            package='hailo_ros2',
            executable='y_detect',
            name='y_detect',
            output='screen'
        ),


    ])