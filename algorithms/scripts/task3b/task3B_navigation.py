#!/usr/bin/env python3

'''
*****************************************************************************************
*
*               ===============================================
*                           StrataCobot (SC) Theme (eYRC 2026-27)
*               ===============================================
*
*  Task 3B Navigation Node — Team 4178
*
*  Subscribes: /ebot_path (TRANSIENT_LOCAL), /odom, /scan, /map
*  Publishes:  /cmd_vel
*  Follows each planned path step with odometry noise filtering and 2D LiDAR
*  local clearance correction for rocks displaced from /map, stopping cleanly
*  within 0.3m/0.15rad of each endpoint.
*
*****************************************************************************************
'''

import rclpy
import sys
import math
import numpy as np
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
WP_REACH_RADIUS = 0.18   # m

# Final waypoint reach – we get very close before switching to yaw alignment
FINAL_REACH = 0.05   # m

# Yaw alignment threshold (we stop rotating when within this)
YAW_DONE = 0.04      # rad  (well inside evaluator 0.15 rad)

# Standing-still threshold
STILL_SPEED = 0.02

# eBot physical geometry for LiDAR clearance calculation
LASER_OFFSET_X  = 0.2555  # laser link x-offset ahead of ebot_base center (m)
EBOT_HALF_LEN   = 0.310   # ebot_base collision half-length (m)
EBOT_HALF_WID   = 0.245   # ebot_base collision half-width (m)
CLEAR_WARN_M    = 0.28    # start smooth LiDAR steering when rock is < 28 cm from chassis
CLEAR_CRIT_M    = 0.12    # critical clearance threshold (m)
MAX_CROSS_TRACK = 0.36    # stay well inside evaluator 0.50 m path corridor


def wrap_angle(angle):
    return math.atan2(math.sin(angle), math.cos(angle))


##################### CLASS DEFINITION #######################

class ebot_nav(Node):
    '''
    Noise-filtered path follower with LiDAR local obstacle avoidance for Task 3B.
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
        self.odom           = None   # filtered (x, y, yaw)
        self.scan           = None   # list of (angle, median_filtered_range)
        self.map_data       = None

        self.current_wp_idx = 0
        self.done           = False
        self.aligning       = False
        self.final_yaw      = 0.0
        self.last_path_stamp = None

        self.get_logger().info('Task 3B eBot nav node initialised. Waiting for path...')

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
        raw_yaw = math.atan2(
            2.0*(ori.w*ori.z + ori.x*ori.y),
            1.0 - 2.0*(ori.y*ori.y + ori.z*ori.z))

        if self.odom is None:
            self.odom = (pos.x, pos.y, raw_yaw)
        else:
            px, py, pyaw = self.odom
            alpha = 0.65
            fx = alpha * pos.x + (1.0 - alpha) * px
            fy = alpha * pos.y + (1.0 - alpha) * py
            fyaw = wrap_angle(pyaw + alpha * wrap_angle(raw_yaw - pyaw))
            self.odom = (fx, fy, fyaw)

    def scancb(self, data):
        raw = np.asarray(data.ranges, dtype=np.float32)
        if raw.size == 0:
            self.scan = []
            return

        # Replace invalid ranges with range_max before 5-ray spatial median filtering
        clean = np.where(
            np.isfinite(raw) & (raw >= data.range_min) & (raw <= data.range_max),
            raw,
            data.range_max
        )
        if clean.size >= 5:
            padded = np.pad(clean, 2, mode='edge')
            windows = np.lib.stride_tricks.sliding_window_view(padded, 5)
            filtered = np.median(windows, axis=1)
        else:
            filtered = clean

        valid = []
        r_max = data.range_max - 0.05
        for i, r in enumerate(filtered):
            if data.range_min <= r < r_max:
                angle = data.angle_min + i * data.angle_increment
                valid.append((angle, float(r)))
        self.scan = valid

    # ------------------------------------------------------------------

    def _cross_track_dist(self, x, y):
        '''
        Distance from (x, y) to the current active route segment.
        '''
        if not self.route:
            return 0.0
        idx = min(self.current_wp_idx, len(self.route) - 1)
        if idx == 0:
            wx, wy = self.route[0]
            return math.hypot(x - wx, y - wy)
        x0, y0 = self.route[idx - 1]
        x1, y1 = self.route[idx]
        dx, dy = x1 - x0, y1 - y0
        seg_len_sq = dx * dx + dy * dy
        if seg_len_sq < 1e-6:
            return math.hypot(x - x1, y - y1)
        t = max(0.0, min(1.0, ((x - x0) * dx + (y - y0) * dy) / seg_len_sq))
        px, py = x0 + t * dx, y0 + t * dy
        return math.hypot(x - px, y - py)

    def _compute_lidar_avoidance(self, x, y):
        '''
        Evaluate 2D LiDAR points in the eBot chassis frame to smoothly steer away
        from physical rocks that stand slightly shifted from /map.
        Returns (avoid_omega, speed_scale).
        '''
        if not self.scan:
            return 0.0, 1.0

        left_clearances = []
        right_clearances = []
        front_clearances = []

        for angle, r in self.scan:
            if abs(angle) > 1.35 or r > 1.3:
                continue
            xr = LASER_OFFSET_X + r * math.cos(angle)
            yr = r * math.sin(angle)

            # Only consider obstacles ahead of the robot's rear axle
            if xr < 0.05:
                continue

            dx = max(0.0, xr - EBOT_HALF_LEN)
            dy = max(0.0, abs(yr) - EBOT_HALF_WID)
            if dx > 0.55 or dy > 0.30:
                continue

            d_clear = math.hypot(dx, dy)
            if d_clear < CLEAR_WARN_M:
                if yr >= 0.0:
                    left_clearances.append(d_clear)
                else:
                    right_clearances.append(d_clear)
                if abs(yr) < (EBOT_HALF_WID + 0.08) and xr > EBOT_HALF_LEN:
                    front_clearances.append(d_clear)

        # Require a multi-ray cluster (>= 3 rays) to confirm a real rock surface
        left_min = min(left_clearances) if len(left_clearances) >= 3 else CLEAR_WARN_M
        right_min = min(right_clearances) if len(right_clearances) >= 3 else CLEAR_WARN_M
        front_min = min(front_clearances) if len(front_clearances) >= 3 else CLEAR_WARN_M

        min_clear = min(left_min, right_min)
        if min_clear >= CLEAR_WARN_M:
            return 0.0, 1.0

        # Do not push further off-track if already near the 0.50m path corridor limit
        xtrack = self._cross_track_dist(x, y)
        if xtrack > MAX_CROSS_TRACK:
            return 0.0, max(0.45, min_clear / CLEAR_WARN_M)

        # Steer away from the closer obstacle side
        urgency = (CLEAR_WARN_M - min_clear) / (CLEAR_WARN_M - CLEAR_CRIT_M + 1e-6)
        urgency = max(0.0, min(1.5, urgency))

        if left_min < right_min:
            # Obstacle on left (y > 0) -> steer right (negative omega)
            avoid_omega = -1.15 * urgency
        else:
            # Obstacle on right (y < 0) -> steer left (positive omega)
            avoid_omega = 1.15 * urgency

        if front_min < CLEAR_CRIT_M:
            speed_scale = 0.20
        elif min_clear < 0.18:
            speed_scale = 0.45
        else:
            speed_scale = 0.70

        return avoid_omega, speed_scale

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

            # Lookahead smoothing across collinear/gentle intermediate waypoints
            if not is_last and dist < 0.35 and (self.current_wp_idx + 1) < len(self.route) - 1:
                nx, ny = self.route[self.current_wp_idx + 1]
                ang1 = math.atan2(ty - y, tx - x)
                ang2 = math.atan2(ny - ty, nx - tx)
                if abs(wrap_angle(ang2 - ang1)) < 0.40:
                    blend = max(0.0, (0.35 - dist) / 0.35) * 0.50
                    tx = (1.0 - blend) * tx + blend * nx
                    ty = (1.0 - blend) * ty + blend * ny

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

            # Apply LiDAR local obstacle avoidance during corridor traversal
            # (disabled within 0.55 m of final docking pose where arena structures sit nearby)
            if dist_to_final > 0.55:
                avoid_omega, speed_scale = self._compute_lidar_avoidance(x, y)
                if avoid_omega != 0.0:
                    angular = float(max(-MAX_ANGULAR, min(MAX_ANGULAR, angular + avoid_omega)))
                    linear *= speed_scale

            # Smooth deceleration on final waypoint approach
            if is_last and dist < 0.25:
                linear = min(0.12, max(0.06, 0.60 * dist))

            tw = Twist()
            tw.linear.x  = float(linear)
            tw.angular.z = float(angular)
            self.cmd_pub.publish(tw)

        except Exception as e:
            self.get_logger().error(f'Navigation error: {e}')
            self.cmd_pub.publish(Twist())


##################### FUNCTION DEFINITION #######################

def main(args=None):
    if args is None:
        args = sys.argv
    if '--ros-args' not in args:
        args = list(args) + ['--ros-args', '-p', 'use_sim_time:=true']
    rclpy.init(args=args)
    ebot_nav_class = ebot_nav()
    try:
        rclpy.spin(ebot_nav_class)
    except KeyboardInterrupt:
        pass
    finally:
        ebot_nav_class.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()

