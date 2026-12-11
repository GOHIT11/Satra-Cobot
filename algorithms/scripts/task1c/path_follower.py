#!/usr/bin/env python3


'''
*****************************************************************************************
*
*        		===============================================
*           		        StrataCobot (SC) Theme (eYRC 2026-27)
*        		===============================================
*
*  This script should be used to implement Task 1C of StrataCobot (SC) Theme (eYRC 2026-27).
*
*  This software is made available on an "AS IS WHERE IS BASIS".
*  Licensee/end user indemnifies and will keep e-Yantra indemnified from
*  any and all claim(s) that emanate from the use of the Software or
*  breach of the terms of this agreement.
*
*****************************************************************************************
'''

# Team ID:          [ 4178 ]
# Author List:		[ Team 4178 ]
# Filename:		    path_follower.py
# Functions:
#			        [ wrap_angle, ebot_nav.__init__, ebot_nav.pathcb,
#			          ebot_nav.mapcb, ebot_nav.odomcb, ebot_nav.scancb,
#			          ebot_nav.get_obstacle_repulsion, ebot_nav.process_navigation, main ]
# Nodes:		    Publishing Topics  - [ /cmd_vel ]
#                   Subscribing Topics - [ /ebot_path, /map, /odom, /scan ]


################### IMPORT MODULES #######################

import rclpy
import sys
import math
from rclpy.node import Node
from rclpy.qos import (
    QoSProfile, QoSDurabilityPolicy,
    QoSReliabilityPolicy, QoSHistoryPolicy,
    qos_profile_sensor_data,
)
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry, Path, OccupancyGrid
from sensor_msgs.msg import LaserScan


##################### TASK CONSTANTS #######################

# Topics
path_topic = '/ebot_path'
map_topic  = '/map'
odom_topic = '/odom'
scan_topic = '/scan'
cmd_topic  = '/cmd_vel'

# Hardware limits (from ebot_description.xacro)
# Chassis collision box: 0.62 x 0.49 m -> half-width ~0.245 m
# LiDAR is mounted 0.2555 m ahead of the base centre
ROBOT_HALF_WIDTH      = 0.28    # m - safety margin
LIDAR_FORWARD_OFFSET  = 0.255   # m - LiDAR x offset from robot centre

# Obstacle detection thresholds (distance from LiDAR)
OBSTACLE_CLEAR_DIST   = 0.90    # m  - start mild steering away
OBSTACLE_DANGER_DIST  = 0.55    # m  - reduce speed heavily

# Waypoint reach radius - tightened to pass within 0.3 m bonus threshold
# Task scores at 0.5 m, bonus needs 0.3 m, we use 0.27 m for safety margin
WP_REACH_RADIUS = 0.27   # m

# Drive limits (kept below hardware max for control headroom)
MAX_LINEAR  = 0.40  # m/s
MAX_ANGULAR = 0.90  # rad/s

# Controller gains - tighter tracking for bonus marks
KP_ANGULAR = 2.00   # heading error -> angular.z (increased for tighter line)
KP_LINEAR  = 0.60   # distance      -> linear.x (slightly reduced for precision)

# Minimum forward speed when aligned
MIN_LINEAR_ALIGNED = 0.10   # m/s

# Slow down when close to waypoint for precision
SLOW_DIST = 0.60    # m - start slowing down when this close to waypoint


##################### HELPER FUNCTIONS #######################

def wrap_angle(angle):
    '''Wrap an angle to the range [-pi, pi].'''
    return math.atan2(math.sin(angle), math.cos(angle))


##################### CLASS DEFINITION #######################

class ebot_nav(Node):
    '''
    ___CLASS___

    Description:    Class which drives the eBot along the route published on
                    /ebot_path through all ten waypoints in order, using:
                      - Pure Pursuit for waypoint following
                      - VFH-lite obstacle avoidance blended into the steering
                    Stops on the final waypoint.
    '''

    def __init__(self):
        '''
        Description:    Initialization of class ebot_nav
        '''

        # use_sim_time is set here, not on the command line, so this node runs on the
        # simulation clock however it is started.
        super().__init__(
            'ebot_nav_node',
            parameter_overrides=[rclpy.parameter.Parameter(
                'use_sim_time', rclpy.Parameter.Type.BOOL, True)])

        # ---- QoS for latched topics (TRANSIENT_LOCAL) ----
        # /ebot_path and /map are published ONCE before this node starts and
        # held for late subscribers. Without TRANSIENT_LOCAL durability the
        # subscription never fires.
        latched_qos = QoSProfile(
            depth=1,
            history=QoSHistoryPolicy.KEEP_LAST,
            reliability=QoSReliabilityPolicy.RELIABLE,
            durability=QoSDurabilityPolicy.TRANSIENT_LOCAL,
        )

        ############ Topic SUBSCRIPTIONS ############

        # Latched: route published once before node starts
        self.path_sub = self.create_subscription(
            Path, path_topic, self.pathcb, latched_qos)

        # Latched: occupancy grid published once at world load
        self.map_sub = self.create_subscription(
            OccupancyGrid, map_topic, self.mapcb, latched_qos)

        self.odom_sub = self.create_subscription(
            Odometry, odom_topic, self.odomcb, 10)

        self.scan_sub = self.create_subscription(
            LaserScan, scan_topic, self.scancb, qos_profile_sensor_data)

        ############ Topic PUBLISHERS ############

        self.cmd_pub = self.create_publisher(Twist, cmd_topic, 10)

        ############ Constructor VARIABLES/OBJECTS ############

        control_rate = 0.05   # 20 Hz control loop
        self.timer = self.create_timer(control_rate, self.process_navigation)

        # Data from callbacks
        self.route    = None   # list of (x, y) tuples
        self.odom     = None   # (x, y, yaw)
        self.scan     = None   # list of (angle_rad, range_m) – valid beams only
        self.map_data = None   # OccupancyGrid (stored, reserved for future use)

        # Navigation state
        self.current_wp_idx = 0   # which waypoint we are heading toward
        self.done           = False

        self.get_logger().info(
            'eBot navigation node initialised. Waiting for route...')

    # ------------------------------------------------------------------

    def pathcb(self, data):

        '''
        Description:    Callback function for the route topic.
                        Use this function to receive the waypoints the eBot has to drive.

        Args:
            data (Path):    The route, as a sequence of poses

        Returns:
        '''
        if self.route is not None:
            # Already have the route - do not overwrite mid-run
            return

        self.route = [
            (p.pose.position.x, p.pose.position.y)
            for p in data.poses
        ]
        self.current_wp_idx = 0

        self.get_logger().info(
            f'Route received: {len(self.route)} waypoints '
            f'in frame "{data.header.frame_id}"')
        for i, (wx, wy) in enumerate(self.route):
            self.get_logger().info(f'  WP{i+1}: ({wx:.3f}, {wy:.3f})')

    def mapcb(self, data):
        '''
        Description:    Callback for /map (OccupancyGrid, latched).
                        Stored for potential future path planning queries.

        Args:
            data (OccupancyGrid):    Rock layout as occupancy grid.
        '''
        if self.map_data is None:
            self.map_data = data
            self.get_logger().info(
                f'Map received: {data.info.width}x{data.info.height} '
                f'cells @ {data.info.resolution:.3f} m/cell')

    def odomcb(self, data):
        '''
        Description:    Callback for /odom.
                        Extracts robot position (x, y) and heading yaw
                        directly from the quaternion.

        Args:
            data (Odometry):    Pose and velocity of the base.
        '''
        pos = data.pose.pose.position
        ori = data.pose.pose.orientation
        # Quaternion -> yaw  (closed-loop: we read odom, not the command)
        yaw = math.atan2(
            2.0 * (ori.w * ori.z + ori.x * ori.y),
            1.0 - 2.0 * (ori.y * ori.y + ori.z * ori.z)
        )
        self.odom = (pos.x, pos.y, yaw)

    def scancb(self, data):
        '''
        Description:    Callback for /scan.
                        Filters out inf and out-of-range readings.
                        Stores list of (angle_rad, range_m) for valid beams.
                        Angle 0 = straight ahead, positive = left.

        Args:
            data (LaserScan):    One 180-degree LiDAR sweep.
        '''
        valid = []
        for i, r in enumerate(data.ranges):
            # Drop inf (no return) and anything outside [range_min, range_max]
            if math.isfinite(r) and data.range_min <= r <= data.range_max:
                angle = data.angle_min + i * data.angle_increment
                valid.append((angle, r))
        self.scan = valid

    # ------------------------------------------------------------------

    def get_obstacle_repulsion(self):
        '''
        Description:    VFH-lite obstacle avoidance.
                        Examines valid LiDAR readings in the forward arc and
                        produces an angular repulsion that steers the robot
                        away from nearby obstacles.

        Returns:
            repulsion_angular (float): Angular correction [rad/s] to blend
                                       into the pursuit angular command.
            obstacle_close    (bool):  True if any obstacle is within the
                                       danger distance in the forward cone.
        '''
        if self.scan is None:
            return 0.0, False

        # Forward cone half-angle (degrees converted to radians)
        HALF_FOV = math.radians(65.0)

        left_weight  = 0.0
        right_weight = 0.0
        obstacle_close = False

        for (angle, r) in self.scan:
            if abs(angle) > HALF_FOV:
                continue  # outside forward cone – ignore

            if r <= OBSTACLE_CLEAR_DIST:
                # Quadratic weight: much heavier the closer the obstacle
                weight = ((OBSTACLE_CLEAR_DIST - r) / OBSTACLE_CLEAR_DIST) ** 2

                if r <= OBSTACLE_DANGER_DIST:
                    obstacle_close = True
                    weight *= 2.5   # extra urgency inside danger zone

                # Positive angle -> obstacle on LEFT  -> push RIGHT (negative)
                # Negative angle -> obstacle on RIGHT -> push LEFT  (positive)
                if angle > 0:
                    left_weight  += weight
                else:
                    right_weight += weight

        # Net repulsion: positive -> steer left, negative -> steer right
        net = right_weight - left_weight
        repulsion = net * 1.4    # repulsion gain
        repulsion = max(-MAX_ANGULAR, min(MAX_ANGULAR, repulsion))

        return repulsion, obstacle_close

    # ------------------------------------------------------------------

    def process_navigation(self):
        '''
        Description:    20 Hz timer callback.
                        Pure Pursuit path following blended with VFH
                        obstacle avoidance. Stops on the final waypoint.
        '''

        try:
            # --- Guard: wait for all required data to arrive ---
            if self.route is None or self.odom is None:
                return

            # --- Already finished: hold stop command ---
            if self.done:
                self.cmd_pub.publish(Twist())
                return

            # --- All waypoints consumed? ---
            if self.current_wp_idx >= len(self.route):
                self.get_logger().info('All waypoints complete. Stopping.')
                self.done = True
                self.cmd_pub.publish(Twist())
                return

            x, y, yaw = self.odom
            tx, ty    = self.route[self.current_wp_idx]
            dist      = math.hypot(tx - x, ty - y)

            # --- Waypoint reached? ---
            if dist < WP_REACH_RADIUS:
                self.get_logger().info(
                    f'Waypoint {self.current_wp_idx + 1}/{len(self.route)} '
                    f'reached at ({x:.2f}, {y:.2f}), dist={dist:.3f} m')
                self.current_wp_idx += 1

                if self.current_wp_idx >= len(self.route):
                    self.get_logger().info('Final waypoint reached. Stopping.')
                    self.done = True
                    self.cmd_pub.publish(Twist())
                    return

                # Update target to next waypoint
                tx, ty = self.route[self.current_wp_idx]
                dist   = math.hypot(tx - x, ty - y)

            # --- Pure Pursuit: bearing to target ---
            heading_error = wrap_angle(math.atan2(ty - y, tx - x) - yaw)

            # --- VFH obstacle repulsion ---
            repulsion, obstacle_close = self.get_obstacle_repulsion()

            # --- Blend pursuit + repulsion ---
            angular = KP_ANGULAR * heading_error + repulsion
            angular = max(-MAX_ANGULAR, min(MAX_ANGULAR, angular))

            # --- Forward speed ---
            # Reduce speed proportionally to heading error magnitude
            turn_factor = max(0.0, 1.0 - abs(heading_error) / math.pi)
            if obstacle_close:
                turn_factor *= 0.5   # slow down near obstacles

            # Also slow when approaching the waypoint for precision
            if dist < SLOW_DIST:
                proximity_factor = dist / SLOW_DIST
                turn_factor *= max(0.4, proximity_factor)

            linear = min(MAX_LINEAR, KP_LINEAR * dist) * turn_factor

            # Minimum creep when nearly aligned and not yet at goal
            if abs(heading_error) < math.radians(25) and dist > WP_REACH_RADIUS:
                linear = max(MIN_LINEAR_ALIGNED, linear)

            # --- Publish velocity command ---
            twist = Twist()
            twist.linear.x  = float(linear)
            twist.angular.z = float(angular)
            self.cmd_pub.publish(twist)

        except Exception as e:
            # Never let an exception kill the node mid-run
            self.get_logger().error(f'Navigation error: {e}')
            self.cmd_pub.publish(Twist())


##################### FUNCTION DEFINITION #######################

def main():
    '''
    Description:    Main function which creates a ROS node and spins around for the
                    ebot_nav class to perform its task.
    '''

    rclpy.init(args=sys.argv)                                        # initialisation

    node = rclpy.create_node('ebot_nav_process')                     # creating ROS node

    node.get_logger().info('Node created: eBot navigation process')  # logging information

    ebot_nav_class = ebot_nav()                                      # creating a new object for class 'ebot_nav'

    rclpy.spin(ebot_nav_class)                                       # spinning on the object to make it alive in ROS 2 DDS

    ebot_nav_class.destroy_node()                                    # destroy node after spin ends

    rclpy.shutdown()                                                 # shutdown process


if __name__ == '__main__':

    main()
