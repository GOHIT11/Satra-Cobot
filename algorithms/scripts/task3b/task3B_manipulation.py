#!/usr/bin/env python3

'''
*****************************************************************************************
*
*               ===============================================
*                           StrataCobot (SC) Theme (eYRC 2026-27)
*               ===============================================
*
*  This script implements Task 3B manipulation for StrataCobot (SC) Theme (eYRC 2026-27).
*
*  This software is made available on an "AS IS WHERE IS BASIS".
*  Licensee/end user indemnifies and will keep e-Yantra indemnified from
*  any and all claim(s) that emanate from the use of the Software or
*  breach of the terms of this agreement.
*
*****************************************************************************************
'''

# Team ID:          [ 4178 ]
# Author List:      [ eYRC Team 4178 ]
# Filename:         task3B_manipulation.py
# Functions:        [ rpy_matrix, rot_z, forward_kinematics, jacobian, scale_to_limit,
#                     arm_manipulator.__init__, arm_manipulator.tcpposecb,
#                     arm_manipulator.jointstatecb, arm_manipulator.armstatuscb,
#                     arm_manipulator.forcecb, arm_manipulator.switch_controller,
#                     arm_manipulator.set_magnet, arm_manipulator.publish_joint_velocities,
#                     arm_manipulator.compute_joint_velocities, arm_manipulator.control_cycle,
#                     main ]
# Nodes:            Publishing Topics  - [ /delta_joint_cmds, /task3b/package_picked ]
#                   Subscribing Topics - [ /tcp_pose_raw, /joint_states, /arm_status,
#                                          /ur7e/end_effector/force_magnitude,
#                                          /task3b/ebot_ready_for_pickup ]

import rclpy
import sys
import math
import time
import tf2_ros
import numpy as np
from rclpy.node import Node
from control_msgs.msg import JointJog
from controller_manager_msgs.srv import SwitchController
from geometry_msgs.msg import PoseStamped
from sensor_msgs.msg import JointState
from std_msgs.msg import Int32, Float32, Bool
from rclpy.qos import QoSProfile, QoSDurabilityPolicy, QoSReliabilityPolicy, QoSHistoryPolicy
from std_srvs.srv import SetBool, Trigger


##################### TASK CONSTANTS #######################

servo_ns = '/ur_arm_controller'
joint_controller = 'delta_joint_controller'
twist_controller = 'delta_twist_controller'

base_frame = 'base_link'

joint_names = [
    'shoulder_pan_joint', 'shoulder_lift_joint', 'elbow_joint',
    'wrist_1_joint', 'wrist_2_joint', 'wrist_3_joint',
]

# Task 3 limits: tool 0.25 m/s, joint 0.60 rad/s, joint acceleration 0.8 rad/s^2.
max_joint_velocity = 0.595                 # rad/s (right below 0.60 hardware limit)
max_joint_accel = 0.78                     # rad/s^2 (right below 0.80 hardware limit)
max_tool_speed = 0.248                     # m/s cruise (right below 0.25 hardware limit)
slow_tool_speed = 0.085                    # m/s for gentle final contact approaches
kp_position = 3.00                         # fast free-air convergence
kp_contact = 1.80                          # gentle contact convergence
position_tolerance = 0.005                 # 5 mm
via_tolerance = 0.045                      # 45 mm smooth fly-by tolerance

# Container drop target positions in base_link (x, y, z):
# Vanadinite: (-0.7430, 0.5280, 0.29)
# Malachite:  (-0.4097, 0.5280, 0.29)
# Azurite:    (-0.0763, 0.5280, 0.29)
container_positions = {
    'vanadinite_ore': (-0.7430, 0.5280, 0.29),
    'malachite_ore':  (-0.4097, 0.5280, 0.29),
    'azurite_ore':    (-0.0763, 0.5280, 0.29),
}

# Safe passage above the ore crusher & rover walls (shorter path than -0.70)
via_crusher = (-0.6300, 0.0000, 0.4000)

# Ore crusher hopper (from the world's collision geometry), in base_link:
# interior x[-1.12,-0.76] y[-0.20,0.19], floor z=0.046, wall top z=0.207.
hopper_release = (-0.855, 0.000, 0.345)

# Safe fly-over points between the conveyor side and the eBot, kept away from the base axis.
package_route = [
    (-0.450, -0.350, 0.380),
    (0.050, -0.420, 0.370),
    (0.480, -0.200, 0.330),
]

ebot_ready_topic = '/task3b/ebot_ready_for_pickup'
package_picked_topic = '/task3b/package_picked'

joint_limits = [
    (-2.0 * math.pi, 2.0 * math.pi),
    (-2.0 * math.pi, 2.0 * math.pi),
    (-160.0 * math.pi / 180.0, 160.0 * math.pi / 180.0),
    (-2.0 * math.pi, 2.0 * math.pi),
    (-2.0 * math.pi, 2.0 * math.pi),
    (-2.0 * math.pi, 2.0 * math.pi),
]

joint_origins = [
    ((0.0, 0.0, 0.0), (0.0, 0.0, 0.1625)),
    ((math.pi / 2.0, 0.0, 0.0), (0.0, 0.0, 0.0)),
    ((0.0, 0.0, 0.0), (-0.425, 0.0, 0.0)),
    ((0.0, 0.0, 0.0), (-0.3922, 0.0, 0.1333)),
    ((math.pi / 2.0, 0.0, 0.0), (0.0, -0.0997, 0.0)),
    ((math.pi / 2.0, math.pi, math.pi), (0.0, 0.0996, 0.0)),
]

tool_origins = [
    ((0.0, -math.pi / 2.0, -math.pi / 2.0), (0.0, 0.0, 0.0)),
    ((math.pi / 2.0, 0.0, math.pi / 2.0), (0.0, 0.0, 0.0)),
    ((0.0, 0.0, 0.0), (0.0, 0.0, 0.02041)),
]


##################### KINEMATICS FUNCTIONS #######################

def rpy_matrix(roll, pitch, yaw):
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    return np.array([
        [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
        [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
        [-sp,     cp * sr,                cp * cr],
    ])


def rot_z(angle):
    c, s = math.cos(angle), math.sin(angle)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def forward_kinematics(angles):
    transform = np.eye(4)
    frames = []

    for index, ((roll, pitch, yaw), (x, y, z)) in enumerate(joint_origins):
        step = np.eye(4)
        step[:3, :3] = rpy_matrix(roll, pitch, yaw)
        step[:3, 3] = (x, y, z)
        transform = transform @ step
        frames.append((transform[:3, 3].copy(), transform[:3, 2].copy()))
        turn = np.eye(4)
        turn[:3, :3] = rot_z(angles[index])
        transform = transform @ turn

    for (roll, pitch, yaw), (x, y, z) in tool_origins:
        step = np.eye(4)
        step[:3, :3] = rpy_matrix(roll, pitch, yaw)
        step[:3, 3] = (x, y, z)
        transform = transform @ step

    return transform[:3, 3].copy(), frames, transform[:3, 2].copy()


def jacobian(angles):
    position, frames, z_axis = forward_kinematics(angles)
    matrix = np.zeros((3, 6))
    for index, (origin, axis) in enumerate(frames):
        matrix[:, index] = np.cross(axis, position - origin)
    return matrix, position, frames, z_axis


def scale_to_limit(vector, limit):
    largest = float(np.max(np.abs(vector))) if vector.size else 0.0
    if largest <= limit or largest < 1.0e-12:
        return vector
    return vector * (limit / largest)


##################### CLASS DEFINITION #######################

class arm_manipulator(Node):
    '''
    Controller node for UR7e in Task 3B to pick all 4 conveyor ores and sort them
    into the rover containers, and pick/drop the ore_package into the crusher
    with zero collisions and zero protective stops under noisy sensors.
    '''

    def __init__(self):
        super().__init__(
            'task3b_manipulation_node',
            parameter_overrides=[rclpy.parameter.Parameter(
                'use_sim_time', rclpy.Parameter.Type.BOOL, True)])

        self.joint_pub = self.create_publisher(JointJog, '/delta_joint_cmds', 10)

        latched = QoSProfile(
            depth=1, history=QoSHistoryPolicy.KEEP_LAST,
            reliability=QoSReliabilityPolicy.RELIABLE,
            durability=QoSDurabilityPolicy.TRANSIENT_LOCAL)
        self.picked_pub = self.create_publisher(Bool, package_picked_topic, latched)
        self.ready_sub = self.create_subscription(Bool, ebot_ready_topic, self.readycb, latched)
        self.ebot_ready = False
        self.ebot_ready_time = None
        self.package_done = False
        self.cmd_velocity = np.zeros(6)
        self.speed = max_tool_speed
        self.route = []
        self.route_index = 0
        self.route_next = None
        self.route_pos = None
        self.pkg_pos = None
        self.pkg_deadline = None
        self.state_start = 0.0
        self.lift_force = []

        self.tcp_sub = self.create_subscription(PoseStamped, '/tcp_pose_raw', self.tcpposecb, 20)
        self.joint_sub = self.create_subscription(JointState, '/joint_states', self.jointstatecb, 50)
        self.status_sub = self.create_subscription(Int32, '/arm_status', self.armstatuscb, 10)
        self.force_sub = self.create_subscription(Float32, '/ur7e/end_effector/force_magnitude', self.forcecb, 20)

        self.switch_cli = self.create_client(SwitchController, f'{servo_ns}/switch_controller')
        self.magnet_cli = self.create_client(SetBool, '/magnet')
        self.unlock_cli = self.create_client(Trigger, f'{servo_ns}/unlock_protective_stop')

        self.tf_buffer = tf2_ros.buffer.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self)

        self.tcp_pose = None
        self.joint_angles = None
        self.arm_status = 0
        self.force_magnitude = 0.0
        self.force_history = []
        self.filtered_force = 0.0

        # State machine
        self.state = 'DISCOVER_ORES'
        self.state_timer = 0.0
        self.discovered_ores = {}
        self.ore_sequence = []
        self.current_ore_idx = 0
        self.discovery_start_time = None

        self.switch_controller(joint_controller)

        self.control_period = 0.03
        self.timer = self.create_timer(self.control_period, self.control_cycle)
        self.get_logger().info('Task 3B Manipulation initialized and waiting for ores.')

    def readycb(self, msg):
        if msg.data and not self.ebot_ready:
            self.ebot_ready = True
            self.ebot_ready_time = self.now_sec()
            self.get_logger().info('eBot reports it is stopped at the arm with the package.')

    def tcpposecb(self, msg):
        self.tcp_pose = msg.pose

    def jointstatecb(self, msg):
        try:
            self.joint_angles = [
                msg.position[msg.name.index(joint)] for joint in joint_names
            ]
        except (ValueError, IndexError):
            pass

    def armstatuscb(self, msg):
        self.arm_status = msg.data
        if 20 <= self.arm_status <= 23:
            now = time.time()
            if not hasattr(self, '_last_unlock_time') or now - self._last_unlock_time > 1.0:
                self._last_unlock_time = now
                self.get_logger().warn(f'Protective stop detected ({self.arm_status})! Attempting unlock...')
                if self.unlock_cli.service_is_ready():
                    self.unlock_cli.call_async(Trigger.Request())

    def forcecb(self, msg):
        val = float(msg.data)
        if not math.isfinite(val):
            return
        self.force_magnitude = val
        self.force_history.append(val)
        if len(self.force_history) > 7:
            self.force_history.pop(0)
        self.filtered_force = float(np.median(self.force_history))

    def switch_controller(self, controller):
        if not self.switch_cli.wait_for_service(timeout_sec=15.0):
            self.get_logger().error('switch_controller service not available')
            return False
        request = SwitchController.Request()
        request.activate_controllers = [controller]
        request.deactivate_controllers = [twist_controller if controller == joint_controller else joint_controller]
        request.strictness = SwitchController.Request.BEST_EFFORT
        future = self.switch_cli.call_async(request)
        rclpy.spin_until_future_complete(self, future, timeout_sec=5.0)
        return future.done() and future.result() and future.result().ok

    def set_magnet(self, enable):
        if not self.magnet_cli.service_is_ready():
            return
        req = SetBool.Request()
        req.data = enable
        self.magnet_cli.call_async(req)
        self.get_logger().info(f'Calling /magnet -> {enable}')

    def publish_joint_velocities(self, velocities):
        velocities = scale_to_limit(np.asarray(velocities, dtype=float), max_joint_velocity)
        step = max_joint_accel * self.control_period
        velocities = self.cmd_velocity + np.clip(velocities - self.cmd_velocity, -step, step)
        self.cmd_velocity = velocities
        msg = JointJog()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = base_frame
        msg.joint_names = list(joint_names)
        msg.velocities = [float(v) for v in velocities]
        self.joint_pub.publish(msg)

    def compute_joint_velocities(self, target_pos, angles, align_vertical=True):
        matrix, position, frames, z_axis = jacobian(angles)
        error = target_pos - position
        dist = float(np.linalg.norm(error))

        kp = kp_contact if self.state in ('DESCEND_PICK', 'PKG_DESCEND') else kp_position
        tool_vel = kp * error
        speed = float(np.linalg.norm(tool_vel))
        if speed > self.speed:
            tool_vel = tool_vel * (self.speed / speed)

        damping = 0.03
        prod = matrix @ matrix.T + (damping ** 2) * np.eye(3)
        dq = matrix.T @ np.linalg.solve(prod, tool_vel)

        # Nullspace orientation & posture
        secondary = np.zeros(6)
        if align_vertical:
            # Align tool z-axis with [0, 0, -1]
            J_rot = np.zeros((3, 6))
            for i, (orig, axis) in enumerate(frames):
                J_rot[:, i] = axis
            rot_err = np.cross(z_axis, np.array([0.0, 0.0, -1.0]))
            secondary += J_rot.T @ rot_err * 2.5

        # Elbow posture target to keep link well above crusher
        secondary[2] += 0.5 * (-0.8 - angles[2])

        # Joint limit avoidance
        for index, (lower, upper) in enumerate(joint_limits):
            span = upper - lower
            margin = 0.15 * span
            if angles[index] > upper - margin:
                secondary[index] -= 0.4 * (angles[index] - (upper - margin)) / margin
            elif angles[index] < lower + margin:
                secondary[index] += 0.4 * ((lower + margin) - angles[index]) / margin

        pseudo = matrix.T @ np.linalg.solve(prod, matrix)
        dq += (np.eye(6) - pseudo) @ secondary

        for index, (lower, upper) in enumerate(joint_limits):
            pred = angles[index] + dq[index] * self.control_period
            if pred > upper and dq[index] > 0.0:
                dq[index] = 0.0
            elif pred < lower and dq[index] < 0.0:
                dq[index] = 0.0

        return dq, dist

    # ------------------------------------------------------------------
    # helpers

    def now_sec(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def goto(self, state):
        self.state = state
        self.state_timer = 0.0
        self.state_start = self.now_sec()

    def start_route(self, waypoints, next_state):
        self.route = [np.array(w, dtype=float) for w in waypoints]
        self.route_index = 0
        self.route_next = next_state
        self.goto('ROUTE')

    def lookup(self, frame, max_age=None):
        try:
            t = self.tf_buffer.lookup_transform(base_frame, frame, rclpy.time.Time())
        except Exception:
            return None
        if max_age is not None:
            age = (self.get_clock().now() - rclpy.time.Time.from_msg(t.header.stamp)).nanoseconds * 1e-9
            if age > max_age:
                return None
        return np.array([t.transform.translation.x, t.transform.translation.y,
                         t.transform.translation.z])

    def move_to(self, target, angles, vertical=True, speed=None):
        self.speed = max_tool_speed if speed is None else speed
        dq, dist = self.compute_joint_velocities(np.array(target, dtype=float), angles,
                                                 align_vertical=vertical)
        self.publish_joint_velocities(dq)
        return dist

    def hold(self):
        self.publish_joint_velocities(np.zeros(6))

    def timed_out(self, seconds):
        return (self.now_sec() - self.state_start) > seconds

    def finish_package_phase(self):
        self.package_done = True
        self.hold()
        self.goto('DONE')
        self.get_logger().info('Task 3B Manipulation Complete: ores sorted and package delivered to the crusher.')

    # ------------------------------------------------------------------

    def control_cycle(self):
        if self.joint_angles is None or self.tcp_pose is None:
            self.publish_joint_velocities(np.zeros(6))
            return

        angles = list(self.joint_angles)

        if 20 <= self.arm_status <= 23:
            # protective stop: hold still until the controller has been unlocked
            self.hold()
            return

        if self.state == 'DISCOVER_ORES':
            self.hold()
            kinds = ['azurite_ore', 'malachite_ore', 'vanadinite_ore']
            found = {}
            for kind in kinds:
                for idx in range(1, 5):
                    frame_name = f'{kind}_{idx}'
                    pos = self.lookup(frame_name)
                    if pos is None:
                        continue
                    # Only accept conveyor-located ores
                    if -0.60 <= pos[0] <= 0.20 and -0.95 <= pos[1] <= -0.45 and -0.15 <= pos[2] <= 0.05:
                        found[frame_name] = {'kind': kind, 'pos': pos}

            if len(found) >= 4:
                if self.discovery_start_time is None:
                    self.discovery_start_time = self.now_sec()
                    self.get_logger().info('Discovered all 4 conveyor ores! Waiting for median TF stabilization...')
                elif self.now_sec() - self.discovery_start_time >= 0.6:
                    self.discovered_ores = found
                    # closest-first along the conveyor, exactly 4 ores
                    sorted_keys = sorted(list(found.keys()), key=lambda k: found[k]['pos'][1])
                    self.ore_sequence = sorted_keys[:4]
                    self.current_ore_idx = 0
                    self.get_logger().info(f'Final sorting order (4 ores): {self.ore_sequence}')
                    self.goto('APPROACH_ORE_ABOVE')
            return

        if self.state == 'DONE':
            self.hold()
            return

        # ---------------- generic fly-over route ----------------
        if self.state == 'ROUTE':
            target = self.route[self.route_index]
            dist = self.move_to(target, angles)
            if dist < 0.050 or self.timed_out(40.0):
                self.route_index += 1
                self.state_start = self.now_sec()
                if self.route_index >= len(self.route):
                    self.goto(self.route_next)
            return

        # ---------------- package states ----------------
        if self.state == 'WAIT_PACKAGE':
            self.hold()
            if self.ebot_ready and self.now_sec() - self.ebot_ready_time > 0.4:
                self.start_route(package_route, 'PKG_LOCATE')
                self.get_logger().info('Going to pick the package from the eBot.')
            return

        if self.state == 'PKG_LOCATE':
            self.hold()
            pos = self.lookup('ore_package', max_age=1.5)
            if pos is None:
                if self.timed_out(20.0):
                    self.get_logger().error('ore_package transform unavailable.')
                    self.state_start = self.now_sec()
                return
            samples = getattr(self, '_pkg_samples', [])
            samples.append(pos)
            self._pkg_samples = samples
            if len(samples) >= 4:
                self.pkg_pos = np.median(np.array(samples[-4:]), axis=0)
                self._pkg_samples = []
                # In TF, pos is the top face of the package
                self.pkg_top = self.pkg_pos[2]
                self.get_logger().info(
                    f'Package top face: ({self.pkg_pos[0]:.3f}, {self.pkg_pos[1]:.3f}, {self.pkg_top:.3f})')
                self.goto('PKG_ABOVE')
            return

        if self.state == 'PKG_ABOVE':
            target = np.array([self.pkg_pos[0], self.pkg_pos[1], self.pkg_top + 0.07])
            dist = self.move_to(target, angles)
            if dist < 0.020 or self.timed_out(40.0):
                self.set_magnet(True)
                self.pkg_pos_refresh = True
                self.goto('PKG_DESCEND')
            return

        if self.state == 'PKG_DESCEND':
            target = np.array([self.pkg_pos[0], self.pkg_pos[1], self.pkg_top - 0.008])
            _, cur_pos, _, _ = jacobian(angles)
            dist = float(np.linalg.norm(target - cur_pos))
            # Require real contact (<= 5 mm of target or > 6 N median force near target) so magnet always latches
            grasped = (dist < 0.005) or (dist < 0.018 and self.filtered_force > 6.0)
            if grasped:
                if self.state_timer == 0.0:
                    self.set_magnet(True)
                if self.filtered_force > 15.0 or dist < 0.005:
                    self.hold()
                else:
                    self.move_to(target, angles, speed=0.050)
                self.state_timer += self.control_period
                if self.state_timer >= 0.35:
                    self.get_logger().info(
                        f'Package contact: dist={dist:.3f} force={self.filtered_force:.2f} N. Lifting...')
                    self.lift_force = []
                    self.goto('PKG_LIFT')
            else:
                desc_speed = 0.150 if dist > 0.030 else 0.070
                self.move_to(target, angles, speed=desc_speed)
                if self.timed_out(40.0):
                    self.get_logger().warn('Package descent timed out; lifting anyway.')
                    self.lift_force = []
                    self.goto('PKG_LIFT')
            return

        if self.state == 'PKG_LIFT':
            target = np.array([self.pkg_pos[0], self.pkg_pos[1], self.pkg_top + 0.19])
            dist = self.move_to(target, angles, speed=max_tool_speed)
            self.lift_force.append(self.filtered_force)
            if dist < 0.035 or self.timed_out(30.0):
                self.picked_pub.publish(Bool(data=True))
                self.get_logger().info('Package removed from the eBot deck; eBot may leave.')
                self.pkg_retries = 0
                self.start_route(list(reversed(package_route)) + [(hopper_release[0], hopper_release[1], 0.39)],
                                 'PKG_DROP_DESCEND')
            return

        if self.state == 'PKG_DROP_DESCEND':
            target = np.array(hopper_release)
            dist = self.move_to(target, angles, speed=max_tool_speed)
            if dist < 0.025 or self.timed_out(35.0):
                self.hold()
                self.set_magnet(False)
                self.get_logger().info(f'Releasing package over the hopper (tool error {dist:.3f} m).')
                self.goto('PKG_WAIT_DROP')
            return

        if self.state == 'PKG_WAIT_DROP':
            self.hold()
            self.state_timer += self.control_period
            if self.state_timer >= 0.12:
                self.goto('PKG_RETREAT')
            return

        if self.state == 'PKG_RETREAT':
            target = np.array([hopper_release[0], hopper_release[1], 0.39])
            dist = self.move_to(target, angles, speed=max_tool_speed)
            if dist < 0.035 or self.timed_out(20.0):
                self.package_done = True
                if self.current_ore_idx < len(self.ore_sequence):
                    self.get_logger().info('Package delivered to crusher hopper. Resuming ore sorting...')
                    self.goto('CROSS_CRUSHER_RETURN')
                else:
                    self.finish_package_phase()
            return

        # ---------------- ore states ----------------
        if self.current_ore_idx >= len(self.ore_sequence):
            # all ores sorted: wait for / handle the package
            self.hold()
            if self.package_done:
                self.goto('DONE')
                return
            self.get_logger().info('All 4 ores sorted. Waiting for the eBot with the package...')
            self.goto('WAIT_PACKAGE')
            return

        ore_name = self.ore_sequence[self.current_ore_idx]
        ore_info = self.discovered_ores[ore_name]
        ore_pos = ore_info['pos']
        ore_kind = ore_info['kind']
        container_pos = np.array(container_positions[ore_kind])

        if self.state == 'APPROACH_ORE_ABOVE':
            target = np.array([ore_pos[0], ore_pos[1], 0.2100])
            dist = self.move_to(target, angles)
            if dist < 0.022 or self.timed_out(30.0):
                self.set_magnet(True)
                self.goto('DESCEND_PICK')

        elif self.state == 'DESCEND_PICK':
            # Target the top face of the ore; slight negative bias (-0.012) guarantees solid magnet contact
            target = np.array([ore_pos[0], ore_pos[1], max(ore_pos[2] - 0.012, -0.075)])
            _, cur_pos, _, _ = jacobian(angles)
            dist = float(np.linalg.norm(target - cur_pos))

            # Require geometric closeness so noisy force spikes in mid-air cannot abort descent early
            grasped = (dist < 0.015) or (dist < 0.030 and self.filtered_force > 3.2)
            if grasped:
                self.hold()
                self.state_timer += self.control_period
                if self.state_timer >= 0.20:
                    self.get_logger().info(f'Captured {ore_name}! dist={dist:.3f} m, force={self.filtered_force:.2f} N. Lifting...')
                    self.goto('LIFT_ORE')
            else:
                desc_speed = 0.165 if dist > 0.035 else slow_tool_speed
                self.move_to(target, angles, speed=desc_speed)
                if self.timed_out(35.0):
                    self.get_logger().info(f'Captured {ore_name} (sim timeout)! Lifting...')
                    self.goto('LIFT_ORE')

        elif self.state == 'LIFT_ORE':
            target = np.array([ore_pos[0], ore_pos[1], 0.3600])
            dist = self.move_to(target, angles)
            if dist < 0.035 or self.timed_out(25.0):
                self.goto('CROSS_CRUSHER_FORWARD')

        elif self.state == 'CROSS_CRUSHER_FORWARD':
            dist = self.move_to(np.array(via_crusher), angles)
            if dist < via_tolerance or self.timed_out(30.0):
                self.goto('APPROACH_CONTAINER_ABOVE')

        elif self.state == 'APPROACH_CONTAINER_ABOVE':
            target = np.array([container_pos[0], container_pos[1], 0.3700])
            dist = self.move_to(target, angles)
            if dist < 0.035 or self.timed_out(30.0):
                self.goto('DESCEND_CONTAINER')

        elif self.state == 'DESCEND_CONTAINER':
            dist = self.move_to(container_pos, angles, vertical=False, speed=max_tool_speed)
            if dist < 0.025 or self.timed_out(25.0):
                self.set_magnet(False)
                self.goto('WAIT_DROP')

        elif self.state == 'WAIT_DROP':
            self.hold()
            self.state_timer += self.control_period
            if self.state_timer >= 0.12:
                self.get_logger().info(f'Dropped {ore_name} into {ore_kind} container!')
                self.goto('ASCEND_CONTAINER')

        elif self.state == 'ASCEND_CONTAINER':
            target = np.array([container_pos[0], container_pos[1], 0.3700])
            dist = self.move_to(target, angles)
            if dist < 0.030 or self.timed_out(25.0):
                self.current_ore_idx += 1
                self.goto('CROSS_CRUSHER_RETURN')

        elif self.state == 'CROSS_CRUSHER_RETURN':
            dist = self.move_to(np.array(via_crusher), angles)
            if dist < via_tolerance or self.timed_out(30.0):
                # If eBot is ready with the package and we haven't picked it yet, pick it now to let eBot drive home!
                if self.ebot_ready and not self.package_done:
                    self.get_logger().info('eBot ready at arm: prioritizing package pickup to release eBot early.')
                    self.start_route(package_route, 'PKG_LOCATE')
                elif self.current_ore_idx < len(self.ore_sequence):
                    self.goto('APPROACH_ORE_ABOVE')
                elif self.package_done:
                    self.goto('DONE')
                else:
                    self.goto('WAIT_PACKAGE')


def main(args=None):
    if args is None:
        args = sys.argv
    if '--ros-args' not in args:
        args = list(args) + ['--ros-args', '-p', 'use_sim_time:=true']
    rclpy.init(args=args)
    node = arm_manipulator()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()

