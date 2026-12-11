#!/usr/bin/env python3

from launch import LaunchDescription
from launch_ros.actions import Node

def generate_launch_description():
    return LaunchDescription([
        Node(
            package='algorithms',
            executable='task3B_perception.py',
            name='task3b_perception',
            output='screen',
            parameters=[{'use_sim_time': True}],
        ),
        Node(
            package='algorithms',
            executable='task3B_manipulation.py',
            name='task3b_manipulation',
            output='screen',
            parameters=[{'use_sim_time': True}],
        ),
        Node(
            package='algorithms',
            executable='task3B_planning.py',
            name='task3b_planning',
            output='screen',
            parameters=[{'use_sim_time': True}],
        ),
        Node(
            package='algorithms',
            executable='task3B_navigation.py',
            name='task3b_navigation',
            output='screen',
            parameters=[{'use_sim_time': True}],
        ),
    ])

