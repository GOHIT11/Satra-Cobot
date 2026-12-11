#!/usr/bin/env python3


'''
*****************************************************************************************
*
*        		===============================================
*           		        StrataCobot (SC) Theme (eYRC 2026-27)
*        		===============================================
*
*  Task 3A Navigation Node — Team 4178
*
*  Subscribes: /ebot_path (TRANSIENT_LOCAL), /odom
*  Publishes:  /cmd_vel
*  Follows each path step; stops cleanly within 0.3m/0.15rad of each endpoint.
*
*****************************************************************************************
'''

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

path_topic = '/ebot_path'
map_topic  = '/map'
odom_topic = '/odom'
scan_topic = '/scan'
cmd_topic  = '/cmd_vel'

# Control limits (DiffDrive hardware ceiling: 0.50 m/s linear, 1.00 rad/s angular)
MAX_LINEAR  = 0.48   # m/s  (high-speed cruise near 0.50 m/s ceiling)
MAX_ANGULAR = 0.98   # rad/s (fast turn response near 1.00 rad/s ceiling)

# Proportional gains
KP_ANGULAR = 2.60    # heading error -> angular.z
KP_LINEAR  = 1.20    # distance -> linear.x

# Minimum creep speed when heading is aligned
MIN_LINEAR_ALIGNED = 0.12   # m/s

# Slow-down zone before final endpoint of leg
SLOW_DIST = 0.50     # m

# Intermediate waypoint reach radius (no braking at intermediate waypoints)
WP_REACH_RADIUS = 0.22   # m

# Final waypoint reach – we get very close before switching to yaw alignment
FINAL_REACH = 0.05   # m

# Yaw alignment threshold (we stop rotating when within this)
YAW_DONE = 0.04      # rad  (well inside evaluator 0.15 rad)

# Standing-still threshold
STILL_SPEED = 0.02

def wrap_angle(angle):
    return math.atan2(math.sin(angle), math.cos(angle))


##################### CLASS DEFINITION #######################

class ebot_nav(Node):
    '''
    Pure-pursuit path follower for Task 3A.
    Reloads the route every time the planner publishes a new path (per step).
    After all waypoints, rotates in place to the end-pose yaw, then stops.
    '''

    def __init__(self):
        super().__init__(
            'ebot_nav_node',
            parameter_overrides=[rclpy.parameter.Parameter(
                'use_sim_time', rclpy.Parameter.Type.BOOL, True)])

        latched_qos = QoSProfile(
            depth=1,
            history=QoSHistoryPolicy.KEEP_LAST,
            reliability=QoSReliabilityPolicy.RELIABLE,
            durability=QoSDurabilityPolicy.TRANSIENT_LOCAL,
        )

        self.path_sub = self.create_subscription(Path, path_topic, self.pathcb, latched_qos)
        self.map_sub  = self.create_subscription(OccupancyGrid, map_topic, self.mapcb, latched_qos)
        self.odom_sub = self.create_subscription(Odometry, odom_topic, self.odomcb, 10)
        self.scan_sub = self.create_subscription(LaserScan, scan_topic, self.scancb, qos_profile_sensor_data)

        self.cmd_pub = self.create_publisher(Twist, cmd_topic, 10)

        self.timer = self.create_timer(0.05, self.process_navigation)   # 20 Hz

        self.route          = None   # list of (x, y)
        self.odom           = None   # (x, y, yaw)
        self.scan           = None
        self.map_data       = None

        self.current_wp_idx = 0
        self.done           = False
        self.aligning       = False
        self.final_yaw      = 0.0
        self.last_path_stamp = None

        self.get_logger().info('eBot nav node initialised. Waiting for path...')

    # ------------------------------------------------------------------

    def pathcb(self, data):
        new_stamp = (data.header.stamp.sec, data.header.stamp.nanosec)
        if new_stamp == self.last_path_stamp:
            return

        self.last_path_stamp = new_stamp
        self.route = [(p.pose.position.x, p.pose.position.y) for p in data.poses]
        self.current_wp_idx = 0
        self.done      = False
        self.aligning  = False

        q = data.poses[-1].pose.orientation
        self.final_yaw = math.atan2(
            2.0*(q.w*q.z + q.x*q.y),
            1.0 - 2.0*(q.y*q.y + q.z*q.z))

        self.get_logger().info(
            f'New path: {len(self.route)} waypoints in "{data.header.frame_id}"')
        for i, (wx, wy) in enumerate(self.route):
            self.get_logger().info(f'  WP{i+1}: ({wx:.3f}, {wy:.3f})')

    def mapcb(self, data):
        if self.map_data is None:
            self.map_data = data
            self.get_logger().info(
                f'Map: {data.info.width}x{data.info.height} @ {data.info.resolution:.3f} m/cell')

    def odomcb(self, data):
        pos = data.pose.pose.position
        ori = data.pose.pose.orientation
        yaw = math.atan2(
            2.0*(ori.w*ori.z + ori.x*ori.y),
            1.0 - 2.0*(ori.y*ori.y + ori.z*ori.z))
        self.odom = (pos.x, pos.y, yaw)

    def scancb(self, data):
        valid = []
        for i, r in enumerate(data.ranges):
            if math.isfinite(r) and data.range_min <= r <= data.range_max:
                angle = data.angle_min + i * data.angle_increment
                valid.append((angle, r))
        self.scan = valid

    # ------------------------------------------------------------------

    def process_navigation(self):
        try:
            if self.route is None or self.odom is None:
                return

            if self.done:
                self.cmd_pub.publish(Twist())
                return

            if self.current_wp_idx >= len(self.route) and not self.aligning:
                self.done = True
                self.cmd_pub.publish(Twist())
                return

            x, y, yaw = self.odom

            # ---- Final yaw alignment phase ----
            if self.aligning:
                target = self.final_yaw

                err = wrap_angle(target - yaw)
                if abs(err) < YAW_DONE:
                    self.get_logger().info(
                        f'Yaw aligned ({yaw:.3f} rad). Step done.')
                    self.done = True
                    self.cmd_pub.publish(Twist())
                    return

                w = float(math.copysign(
                    max(0.15, min(MAX_ANGULAR, 2.4 * abs(err))), err))
                tw = Twist()
                tw.angular.z = w
                self.cmd_pub.publish(tw)
                return

            # ---- Waypoint following ----
            tx, ty  = self.route[self.current_wp_idx]
            dist    = math.hypot(tx-x, ty-y)
            is_last = (self.current_wp_idx == len(self.route) - 1)
            reach_r = FINAL_REACH if is_last else WP_REACH_RADIUS

            if dist < reach_r:
                self.get_logger().info(
                    f'WP {self.current_wp_idx+1}/{len(self.route)} '
                    f'at ({x:.2f},{y:.2f}) dist={dist:.3f}')
                self.current_wp_idx += 1

                if self.current_wp_idx >= len(self.route):
                    self.get_logger().info('Final WP reached. Starting yaw alignment.')
                    self.aligning = True
                    self.cmd_pub.publish(Twist())
                    return

                tx, ty  = self.route[self.current_wp_idx]
                dist    = math.hypot(tx-x, ty-y)
                is_last = (self.current_wp_idx == len(self.route) - 1)
                reach_r = FINAL_REACH if is_last else WP_REACH_RADIUS

            # ---- Pure pursuit heading ----
            heading_error = wrap_angle(math.atan2(ty-y, tx-x) - yaw)
            angular = float(max(-MAX_ANGULAR, min(MAX_ANGULAR, KP_ANGULAR * heading_error)))

            # ---- Speed control ----
            # Cruise at full speed through intermediate waypoints; only decelerate near final goal
            fx_end, fy_end = self.route[-1]
            dist_to_final = math.hypot(fx_end - x, fy_end - y)
            turn_factor = max(0.0, 1.0 - abs(heading_error) / (0.75 * math.pi))

            if dist_to_final < SLOW_DIST:
                prox = dist_to_final / SLOW_DIST
                turn_factor *= max(0.30, prox)

            linear = float(min(MAX_LINEAR, KP_LINEAR * dist_to_final) * turn_factor)

            # Large heading error: pivot in place (no forward arc into rocks)
            if abs(heading_error) > 0.65:
                tw = Twist()
                tw.angular.z = float(math.copysign(
                    max(0.25, min(MAX_ANGULAR, 2.2 * abs(heading_error))), heading_error))
                self.cmd_pub.publish(tw)
                return

            # Minimum creep when roughly aligned
            if abs(heading_error) < math.radians(25) and dist > reach_r:
                linear = max(MIN_LINEAR_ALIGNED, linear)

            # Smooth deceleration on final waypoint approach
            if is_last and dist < 0.25:
                linear = min(0.12, max(0.06, 0.60 * dist))

            tw = Twist()
            tw.linear.x  = linear
            tw.angular.z = angular
            self.cmd_pub.publish(tw)

        except Exception as e:
            self.get_logger().error(f'Navigation error: {e}')
            self.cmd_pub.publish(Twist())


##################### FUNCTION DEFINITION #######################

def main():
    rclpy.init(args=sys.argv)
    node = rclpy.create_node('ebot_nav_process')
    node.get_logger().info('Node created: eBot navigation process')
    ebot_nav_class = ebot_nav()
    rclpy.spin(ebot_nav_class)
    ebot_nav_class.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
