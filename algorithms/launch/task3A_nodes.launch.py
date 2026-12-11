#!/usr/bin/env python3

from launch import LaunchDescription
from launch_ros.actions import Node

def generate_launch_description():
    return LaunchDescription([
        Node(
            package='algorithms',
            executable='task3A_perception.py',
            name='task3a_perception',
            output='screen',
            parameters=[{'use_sim_time': True}],
        ),
        Node(
            package='algorithms',
            executable='task3A_manipulation.py',
            name='task3a_manipulation',
            output='screen',
            parameters=[{'use_sim_time': True}],
        ),
        Node(
            package='algorithms',
            executable='task3A_planning.py',
            name='task3a_planning',
            output='screen',
            parameters=[{'use_sim_time': True}],
        ),
        Node(
            package='algorithms',
            executable='task3A_navigation.py',
            name='task3a_navigation',
            output='screen',
            parameters=[{'use_sim_time': True}],
        ),
    ])
