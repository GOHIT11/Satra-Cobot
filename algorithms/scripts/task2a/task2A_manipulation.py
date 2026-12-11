#!/usr/bin/env python3

'''
*****************************************************************************************
*
*               ===============================================
*                           StrataCobot (SC) Theme (eYRC 2026-27)
*               ===============================================
*
*  This script implements Task 2A manipulation for StrataCobot (SC) Theme (eYRC 2026-27).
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
# Filename:         task2A_manipulation.py
# Functions:        [ rpy_matrix, rot_z, forward_kinematics, jacobian, scale_to_limit,
#                     arm_manipulator.__init__, arm_manipulator.tcpposecb,
#                     arm_manipulator.jointstatecb, arm_manipulator.armstatuscb,
#                     arm_manipulator.forcecb, arm_manipulator.switch_controller,
#                     arm_manipulator.set_magnet, arm_manipulator.publish_joint_velocities,
#                     arm_manipulator.compute_joint_velocities, arm_manipulator.control_cycle,
#                     main ]
# Nodes:            Publishing Topics  - [ /delta_joint_cmds ]
#                   Subscribing Topics - [ /tcp_pose_raw, /joint_states, /arm_status,
#                                          /ur7e/end_effector/force_magnitude ]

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
from std_msgs.msg import Int32, Float32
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

cap_joint_rps = 0.35
max_joint_velocity = cap_joint_rps * 0.80  # 0.280 rad/s
max_tool_speed = 0.110                     # 0.110 m/s
kp_position = 1.30
position_tolerance = 0.005                 # 5 mm
via_tolerance = 0.020                      # 20 mm

# Container drop target positions in base_link (x, y, z):
# Vanadinite: (-0.7430, 0.5280, 0.25)
# Malachite:  (-0.4097, 0.5280, 0.25)
# Azurite:    (-0.0763, 0.5280, 0.25)
container_positions = {
    'vanadinite_ore': (-0.7430, 0.5280, 0.25),
    'malachite_ore':  (-0.4097, 0.5280, 0.25),
    'azurite_ore':    (-0.0763, 0.5280, 0.25),
}

# Safe passage above the ore crusher
via_crusher = (-0.7000, 0.0000, 0.4000)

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
    Controller node for UR7e to pick all 4 conveyor ores and sort them
    into the rover containers with zero collisions and zero protective stops.
    '''

    def __init__(self):
        super().__init__(
            'task2a_manipulation_node',
            parameter_overrides=[rclpy.parameter.Parameter(
                'use_sim_time', rclpy.Parameter.Type.BOOL, True)])

        self.joint_pub = self.create_publisher(JointJog, '/delta_joint_cmds', 10)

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

        self.control_period = 0.05
        self.timer = self.create_timer(self.control_period, self.control_cycle)

        self.switch_controller(joint_controller)

        # State machine
        self.state = 'DISCOVER_ORES'
        self.state_timer = 0.0
        self.discovered_ores = {}
        self.ore_sequence = []
        self.current_ore_idx = 0

        self.discovery_start_time = None
        self.get_logger().info('Task 2A Manipulation initialized and waiting for ores.')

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
        self.force_magnitude = msg.data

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

        tool_vel = kp_position * error
        speed = float(np.linalg.norm(tool_vel))
        if speed > max_tool_speed:
            tool_vel = tool_vel * (max_tool_speed / speed)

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

    def control_cycle(self):
        if self.joint_angles is None or self.tcp_pose is None:
            self.publish_joint_velocities(np.zeros(6))
            return

        angles = list(self.joint_angles)

        # STATE MACHINE
        if self.state == 'DISCOVER_ORES':
            self.publish_joint_velocities(np.zeros(6))
            kinds = ['azurite_ore', 'malachite_ore', 'vanadinite_ore']
            found = {}
            for kind in kinds:
                for idx in range(1, 5):
                    frame_name = f'{kind}_{idx}'
                    if self.tf_buffer.can_transform(base_frame, frame_name, rclpy.time.Time()):
                        try:
                            t = self.tf_buffer.lookup_transform(base_frame, frame_name, rclpy.time.Time())
                            pos = np.array([
                                t.transform.translation.x,
                                t.transform.translation.y,
                                t.transform.translation.z
                            ])
                            # Only accept conveyor-located ores
                            if -0.55 <= pos[0] <= 0.15 and -0.95 <= pos[1] <= -0.45 and -0.15 <= pos[2] <= 0.05:
                                found[frame_name] = {'kind': kind, 'pos': pos}
                        except Exception:
                            pass

            if len(found) >= 4:
                if self.discovery_start_time is None:
                    self.discovery_start_time = time.time()
                    self.get_logger().info(f'Discovered all 4 conveyor ores! Waiting 3.5s for tf stabilization...')

                elif time.time() - self.discovery_start_time >= 3.5:
                    self.discovered_ores = found
                    # Sort ores by Y position along conveyor (closest first)
                    # Limit strictly to exactly 4 ores
                    sorted_keys = sorted(list(found.keys()), key=lambda k: found[k]['pos'][1])
                    self.ore_sequence = sorted_keys[:4]
                    self.current_ore_idx = 0
                    self.get_logger().info(f'Final sorting order (4 ores): {self.ore_sequence}')
                    self.state = 'APPROACH_ORE_ABOVE'
            return

        if self.state == 'DONE':
            self.publish_joint_velocities(np.zeros(6))
            return

        if self.current_ore_idx >= len(self.ore_sequence):
            self.publish_joint_velocities(np.zeros(6))
            self.state = 'DONE'
            self.get_logger().info('Task 2A Manipulation Complete: All 4 ores sorted successfully!')
            return

        ore_name = self.ore_sequence[self.current_ore_idx]
        ore_info = self.discovered_ores[ore_name]
        ore_pos = ore_info['pos']
        ore_kind = ore_info['kind']
        container_pos = np.array(container_positions[ore_kind])

        if self.state == 'APPROACH_ORE_ABOVE':
            target = np.array([ore_pos[0], ore_pos[1], 0.3800])
            dq, dist = self.compute_joint_velocities(target, angles, align_vertical=True)
            self.publish_joint_velocities(dq)
            if dist < 0.010:
                self.set_magnet(True)
                self.state = 'DESCEND_PICK'
                self.state_timer = 0.0

        elif self.state == 'DESCEND_PICK':
            target = np.array([ore_pos[0], ore_pos[1], ore_pos[2]])
            dq, dist = self.compute_joint_velocities(target, angles, align_vertical=True)
            self.publish_joint_velocities(dq)

            grasped = (dist < position_tolerance) or (self.force_magnitude > 4.0)
            if grasped:
                self.state_timer += self.control_period
                if self.state_timer >= 0.5:
                    self.get_logger().info(f'Captured {ore_name}! Force: {self.force_magnitude:.2f} N. Lifting...')
                    self.state = 'LIFT_ORE'

        elif self.state == 'LIFT_ORE':
            target = np.array([ore_pos[0], ore_pos[1], 0.4000])
            dq, dist = self.compute_joint_velocities(target, angles, align_vertical=True)
            self.publish_joint_velocities(dq)
            if dist < 0.015:
                self.state = 'CROSS_CRUSHER_FORWARD'

        elif self.state == 'CROSS_CRUSHER_FORWARD':
            target = np.array(via_crusher)
            dq, dist = self.compute_joint_velocities(target, angles, align_vertical=True)
            self.publish_joint_velocities(dq)
            if dist < via_tolerance:
                self.state = 'APPROACH_CONTAINER_ABOVE'

        elif self.state == 'APPROACH_CONTAINER_ABOVE':
            target = np.array([container_pos[0], container_pos[1], 0.4000])
            dq, dist = self.compute_joint_velocities(target, angles, align_vertical=True)
            self.publish_joint_velocities(dq)
            if dist < 0.015:
                self.state = 'DESCEND_CONTAINER'

        elif self.state == 'DESCEND_CONTAINER':
            target = container_pos
            dq, dist = self.compute_joint_velocities(target, angles, align_vertical=False)
            self.publish_joint_velocities(dq)
            if dist < 0.010:
                self.set_magnet(False)
                self.state = 'WAIT_DROP'
                self.state_timer = 0.0

        elif self.state == 'WAIT_DROP':
            self.publish_joint_velocities(np.zeros(6))
            self.state_timer += self.control_period
            if self.state_timer >= 1.2:
                self.get_logger().info(f'Dropped {ore_name} into {ore_kind} container!')
                self.state = 'ASCEND_CONTAINER'

        elif self.state == 'ASCEND_CONTAINER':
            target = np.array([container_pos[0], container_pos[1], 0.4000])
            dq, dist = self.compute_joint_velocities(target, angles, align_vertical=True)
            self.publish_joint_velocities(dq)
            if dist < 0.015:
                self.current_ore_idx += 1
                if self.current_ore_idx < len(self.ore_sequence):
                    self.state = 'CROSS_CRUSHER_RETURN'
                else:
                    self.state = 'RETURN_HOME'

        elif self.state == 'CROSS_CRUSHER_RETURN':
            target = np.array(via_crusher)
            dq, dist = self.compute_joint_velocities(target, angles, align_vertical=True)
            self.publish_joint_velocities(dq)
            if dist < via_tolerance:
                self.state = 'APPROACH_ORE_ABOVE'

        elif self.state == 'RETURN_HOME':
            target = np.array(via_crusher)
            dq, dist = self.compute_joint_velocities(target, angles, align_vertical=True)
            self.publish_joint_velocities(dq)
            if dist < via_tolerance:
                self.publish_joint_velocities(np.zeros(6))
                self.state = 'DONE'
                self.get_logger().info('Task 2A Manipulation Complete: All 4 ores sorted successfully!')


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
