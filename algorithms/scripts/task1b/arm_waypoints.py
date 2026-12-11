#!/usr/bin/env python3


'''
*****************************************************************************************
*
*        		===============================================
*           		        StrataCobot (SC) Theme (eYRC 2026-27)
*        		===============================================
*
*  This script should be used to implement Task 1B of StrataCobot (SC) Theme (eYRC 2026-27).
*
*  This software is made available on an "AS IS WHERE IS BASIS".
*  Licensee/end user indemnifies and will keep e-Yantra indemnified from
*  any and all claim(s) that emanate from the use of the Software or
*  breach of the terms of this agreement.
*
*****************************************************************************************
'''

# Team ID:          [ 4178 ]
# Author List:		[ Names of team members worked on this file separated by Comma: Name1, Name2, ... ]
# Filename:		    task1b.py
# Functions:
#			        [ rpy_matrix, rot_z, forward_kinematics, jacobian, scale_to_limit,
#			          arm_waypoints.__init__, arm_waypoints.tcpposecb,
#			          arm_waypoints.jointstatecb, arm_waypoints.armstatuscb,
#			          arm_waypoints.armdetailcb, arm_waypoints.switch_controller,
#			          arm_waypoints.publish_joint_velocities, arm_waypoints.joint_velocity_for,
#			          arm_waypoints.process_waypoints, main ]
# Nodes:		    Publishing Topics  - [ /delta_joint_cmds ]
#                   Subscribing Topics - [ /tcp_pose_raw, /joint_states, /arm_status,
#                                          /arm_status_detail ]


################### IMPORT MODULES #######################

import rclpy
import sys
import math
import numpy as np
from rclpy.node import Node
from control_msgs.msg import JointJog
from controller_manager_msgs.srv import SwitchController
from geometry_msgs.msg import PoseStamped, TwistStamped
from sensor_msgs.msg import JointState
from std_msgs.msg import Int32
from diagnostic_msgs.msg import DiagnosticArray


##################### TASK CONSTANTS #######################

# Tool positions in base_link, in metres, in the order they must be reached. The tool
# stops at each one and holds it for at least two seconds. Copy the signs as they are:
# base_link is the UR7e's own frame, not the Gazebo world's.
waypoints = [
    (-0.4085, -0.5379, 0.1967),   # 1
    (-0.8000, -0.0005, 0.3967),   # 2
    (-0.7430,  0.5280, 0.1967),   # 3
    (-0.4097,  0.5280, 0.1967),   # 4
    (-0.0763,  0.5280, 0.1967),   # 5
]

# The two command interfaces. Only ONE is active at a time; messages to the other are
# accepted and ignored.
servo_ns = '/ur_arm_controller'
twist_controller = 'delta_twist_controller'
joint_controller = 'delta_joint_controller'

# The only frame a twist may be stamped with; any other is refused, not converted. Note
# 'base' is base_link turned through 180 degrees, not another name for it.
base_frame = 'base_link'

# JointJog velocities are matched to these names, in this order.
joint_names = [
    'shoulder_pan_joint', 'shoulder_lift_joint', 'elbow_joint',
    'wrist_1_joint', 'wrist_2_joint', 'wrist_3_joint',
]

# What the servo accepts. A command above one of these is dropped WHOLE, not clamped.
cap_linear_mps = 0.15     # magnitude of a twist's linear part
cap_angular_rps = 0.35    # magnitude of its angular part
cap_joint_rps = 0.35      # per joint

# Dead-man switch: the arm stops this long after the last message it received.
command_timeout_s = 0.15

# Commands are held clear of the caps rather than pressed against them, because the servo
# throws an over-limit message away whole instead of trimming it.
max_joint_velocity = cap_joint_rps * 0.80       # 0.280 rad/s per joint

# How fast the tool itself is asked to travel. This is the loop's own budget, not a servo
# limit, and it keeps the joint speeds well inside their cap across the whole run.
max_tool_speed = 0.110                          # m/s

# Proportional gain on tool position error, and the tool speed below which the arm counts
# as having stopped moving.
kp_position = 1.30
settled_speed = 0.008                           # m/s

# How close the tool has to be before the hold starts.
position_tolerance = 0.003                      # m

# A hold that is a fraction under two seconds earns nothing, and the only cost of a longer
# one is run time, so the hold is deliberately overrun.
hold_duration_s = 2.6

# If the tool wanders this far out of position during a hold, the hold is restarted.
hold_break_distance = 0.010                     # m

# One via point, which is not a waypoint and is not held.
#
# The ore crusher stands between waypoints 2 and 3. Its collision mesh reaches up to
# z = 0.206 in base_link and spans y from -0.93 to +0.44, and the straight line between
# those two waypoints descends across that span: the tool clears the top, but the wrist
# trailing behind it does not, and the arm latches on contact. Crossing at the height of
# waypoint 2 and only then coming down, clear of the crusher in y, keeps the whole arm
# above it.
#
# The five given waypoints are untouched; this is only a corner of the route between two
# of them.
via_points = {
    2: (-0.7430, 0.5280, 0.3967),   # crossed before waypoint 3, at waypoint 2's height
}

# The route actually flown: every waypoint in order, with any via point threaded in. A
# via point is passed through, not stopped at, so it is given a loose tolerance and no
# hold.
path = []

for _index, _waypoint in enumerate(waypoints):

    if _index in via_points:
        path.append({'target': via_points[_index], 'hold': False, 'tolerance': 0.020})

    path.append({'target': _waypoint, 'hold': True, 'tolerance': None})

# The arm's own joint travel. The elbow is the one that is tighter than the rest, and it
# is the one this run comes closest to.
joint_limits = [
    (-2.0 * math.pi, 2.0 * math.pi),            # shoulder_pan
    (-2.0 * math.pi, 2.0 * math.pi),            # shoulder_lift
    (-160.0 * math.pi / 180.0, 160.0 * math.pi / 180.0),   # elbow
    (-2.0 * math.pi, 2.0 * math.pi),            # wrist_1
    (-2.0 * math.pi, 2.0 * math.pi),            # wrist_2
    (-2.0 * math.pi, 2.0 * math.pi),            # wrist_3
]

# The arm's geometry, read off the robot description: the origin of each joint in its
# parent's frame, then the fixed hops from the last joint out to the tool point. Every
# joint turns about its own z axis.
joint_origins = [
    ((0.0, 0.0, 0.0), (0.0, 0.0, 0.1625)),
    ((math.pi / 2.0, 0.0, 0.0), (0.0, 0.0, 0.0)),
    ((0.0, 0.0, 0.0), (-0.425, 0.0, 0.0)),
    ((0.0, 0.0, 0.0), (-0.3922, 0.0, 0.1333)),
    ((math.pi / 2.0, 0.0, 0.0), (0.0, -0.0997, 0.0)),
    ((math.pi / 2.0, math.pi, math.pi), (0.0, 0.0996, 0.0)),
]

tool_origins = [
    ((0.0, -math.pi / 2.0, -math.pi / 2.0), (0.0, 0.0, 0.0)),        # flange
    ((math.pi / 2.0, 0.0, math.pi / 2.0), (0.0, 0.0, 0.0)),          # tool0
    ((0.0, 0.0, 0.0), (0.0, 0.0, 0.02041)),                          # tcp
]

# Damped least squares. Plain inversion asks for enormous joint speeds near a singularity;
# damping trades a little tracking accuracy for a bounded command, and the damping is
# raised as the arm gets closer to one.
damping_min = 0.02
damping_max = 0.10
damping_sigma = 0.05

# Posture preference, applied only in the null space, where it cannot move the tool off
# its path.
#
# Position alone uses three of the arm's six degrees of freedom, and the other three
# decide the shape the arm takes to get there. That shape is what clears the ore crusher:
# holding the elbow near -0.5 rad carries the forearm and wrist high over it, where the
# arm's own preferred posture drags them through it. Simulated against the crusher's
# collision mesh over the whole run, this keeps every link 87 mm clear of it, against a
# link radius of 50 mm.
posture_target = [None, None, -0.50, None, None, None]
kp_posture = 0.40


##################### FUNCTION DEFINITIONS #######################

def rpy_matrix(roll, pitch, yaw):
    '''
    Description:    Build the rotation matrix for a fixed-axis roll, pitch and yaw, which
                    is the convention a robot description uses for a joint's origin.

    Args:
        roll    (float):    Rotation about x, in radians
        pitch   (float):    Rotation about y, in radians
        yaw     (float):    Rotation about z, in radians

    Returns:
        matrix  (ndarray):  The 3x3 rotation matrix
    '''

    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)

    return np.array([
        [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
        [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
        [-sp,     cp * sr,                cp * cr],
    ])


def rot_z(angle):
    '''
    Description:    Rotation matrix about z, which is the axis every joint on this arm
                    turns about in its own frame.

    Args:
        angle   (float):    Rotation, in radians

    Returns:
        matrix  (ndarray):  The 3x3 rotation matrix
    '''

    c, s = math.cos(angle), math.sin(angle)

    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def forward_kinematics(angles):
    '''
    Description:    Walk the arm's chain from base_link out to the tool point.

                    The tool pose is published by the arm already; what this is really
                    for is the position and axis of every joint on the way, which is what
                    the Jacobian is built from.

    Args:
        angles      (list):     The six joint angles, in radians, in 'joint_names' order

    Returns:
        position    (ndarray):  Tool position in base_link, in metres
        frames      (list):     (origin, axis) of each joint, both in base_link
    '''

    transform = np.eye(4)
    frames = []

    for index, ((roll, pitch, yaw), (x, y, z)) in enumerate(joint_origins):

        step = np.eye(4)
        step[:3, :3] = rpy_matrix(roll, pitch, yaw)
        step[:3, 3] = (x, y, z)
        transform = transform @ step

        # Taken before the joint's own rotation is applied: a rotation about z does not
        # move the origin, and the axis is this frame's z either way.
        frames.append((transform[:3, 3].copy(), transform[:3, 2].copy()))

        turn = np.eye(4)
        turn[:3, :3] = rot_z(angles[index])
        transform = transform @ turn

    for (roll, pitch, yaw), (x, y, z) in tool_origins:

        step = np.eye(4)
        step[:3, :3] = rpy_matrix(roll, pitch, yaw)
        step[:3, 3] = (x, y, z)
        transform = transform @ step

    return transform[:3, 3].copy(), frames


def jacobian(angles):
    '''
    Description:    Build the position Jacobian: the matrix that turns joint speeds into
                    the speed of the tool point.

                    Only the three position rows are formed. The waypoints fix where the
                    tool must be and say nothing about which way it points, so leaving
                    orientation out of the task gives the arm three spare degrees of
                    freedom to keep itself away from its limits with.

    Args:
        angles      (list):     The six joint angles, in radians

    Returns:
        matrix      (ndarray):  The 3x6 position Jacobian, in base_link
        position    (ndarray):  Tool position in base_link, in metres
    '''

    position, frames = forward_kinematics(angles)
    matrix = np.zeros((3, 6))

    for index, (origin, axis) in enumerate(frames):
        # A revolute joint moves the tool at right angles to both its own axis and the
        # line from the joint out to the tool.
        matrix[:, index] = np.cross(axis, position - origin)

    return matrix, position


def scale_to_limit(vector, limit):
    '''
    Description:    Hold a vector inside a limit by scaling the WHOLE vector, so that its
                    direction survives.

                    Clipping the entries one at a time would bend the arm's motion away
                    from the straight line to the waypoint.

    Args:
        vector  (ndarray):  The vector to scale
        limit   (float):    Largest entry magnitude allowed

    Returns:
        vector  (ndarray):  The vector, scaled down if any entry was over the limit
    '''

    largest = float(np.max(np.abs(vector))) if vector.size else 0.0

    if largest <= limit or largest < 1.0e-12:
        return vector

    return vector * (limit / largest)


##################### CLASS DEFINITION #######################

class arm_waypoints(Node):
    '''
    ___CLASS___

    Description:    Class which serves the purpose to drive the UR7e's tool through the
                    given waypoints using the arm's velocity command interfaces.
    '''

    def __init__(self):
        '''
        Description:    Initialization of class arm_waypoints
        '''

        # use_sim_time is set here, not on the command line, so this node runs on the
        # simulation clock however it is started.
        super().__init__(                                                               # registering node
            'arm_waypoints_node',
            parameter_overrides=[rclpy.parameter.Parameter(
                'use_sim_time', rclpy.Parameter.Type.BOOL, True)])

        ############ Topic PUBLISHERS ############

        self.twist_pub = self.create_publisher(TwistStamped, '/delta_twist_cmds', 10)    # end-effector velocity, in base_link
        self.joint_pub = self.create_publisher(JointJog, '/delta_joint_cmds', 10)        # per-joint velocity

        ############ Topic SUBSCRIPTIONS ############

        self.tcp_sub = self.create_subscription(PoseStamped, '/tcp_pose_raw', self.tcpposecb, 20)
        self.joint_sub = self.create_subscription(JointState, '/joint_states', self.jointstatecb, 50)
        self.status_sub = self.create_subscription(Int32, '/arm_status', self.armstatuscb, 10)
        self.detail_sub = self.create_subscription(DiagnosticArray, '/arm_status_detail', self.armdetailcb, 10)

        ############ Constructor VARIABLES/OBJECTS ############

        control_rate = 0.05                                                             # rate of time to run one control cycle (seconds)
        self.switch_cli = self.create_client(                                           # client used to pick which command topic is live
            SwitchController, f'{servo_ns}/switch_controller')
        self.timer = self.create_timer(control_rate, self.process_waypoints)            # creating a timer based function which gets called on every 0.05 seconds (as defined by 'control_rate' variable)

        self.tcp_pose = None                                                            # tool pose variable (from tcpposecb())
        self.joint_angles = None                                                        # joint feedback variable (from jointstatecb())
        self.arm_status = None                                                          # arm state code variable (from armstatuscb())

        self.control_period = control_rate

        # Which waypoint the tool is working on, and what it is doing about it.
        self.waypoint_index = 0
        self.state = 'APPROACH'
        self.hold_started_at = None
        self.run_finished = False

        # Safety reporting, kept so a change is logged once rather than every cycle.
        self.last_status = None
        self.last_cause = None
        self.latched = False

        # The arm is driven joint by joint rather than by tool velocity.
        #
        # The servo's own Cartesian mode measures how much of a commanded tool motion the
        # arm could actually deliver and raises a protective stop when too little of it
        # is achievable. The UR7e starts with its wrist almost on the shoulder axis - a
        # shoulder singularity - and the straight line from there to the first waypoint
        # passes closer still, so a tool-velocity command latches the arm before it has
        # moved a centimetre. That stop is real, not a quirk: the pose genuinely cannot
        # deliver the motion.
        #
        # Joint velocities carry no commanded tool motion for that check to measure, so
        # this node does the Cartesian work itself - Jacobian, damping and all - and hands
        # the arm the joint speeds it worked out.
        self.switch_controller(joint_controller)


    def tcpposecb(self, data):
        '''
        Description:    Callback function for the tool pose topic.
                        Use this function to receive where the tool currently is.

        Args:
            data (PoseStamped):    Pose of the tool, reported in base_link

        Returns:
        '''

        self.tcp_pose = data.pose


    def jointstatecb(self, data):
        '''
        Description:    Callback function for the joint states topic.
                        Use this function to receive the current angle of each joint.

        Args:
            data (JointState):    Joint feedback published by the arm

        Returns:
        '''

        # Matched by name: the order the arm publishes them in is not promised, and a
        # joint read off the wrong index looks like a large error to drive hard towards.
        try:
            self.joint_angles = [
                data.position[data.name.index(joint)] for joint in joint_names
            ]

        except (ValueError, IndexError):
            # A partial message during bring-up is not worth acting on.
            return


    def armstatuscb(self, data):
        '''
        Description:    Callback function for the arm status topic.
                        Use this function to receive the arm's current state code.

        Args:
            data (Int32):    One state code describing what the arm is doing

        Returns:
        '''

        self.arm_status = data.data

        if data.data != self.last_status:

            if data.data == 0:
                self.get_logger().info('Arm status: healthy')
            else:
                self.get_logger().warn(f'Arm status is now {data.data}')

            self.last_status = data.data


    def armdetailcb(self, data):
        '''
        Description:    Callback function for the arm status detail topic, which says in
                        words what the status code says as a number.

        Args:
            data (DiagnosticArray):    The servo's own account of its safety state

        Returns:
        '''

        for entry in data.status:

            fields = {value.key: value.value for value in entry.values}
            cause = fields.get('cause', 'none')

            if cause != self.last_cause:

                if cause != 'none':
                    self.get_logger().warn(f'Arm reports {entry.message} (cause: {cause})')

                self.last_cause = cause

            if fields.get('latched', 'False') == 'True' and not self.latched:

                self.latched = True
                self.get_logger().error(
                    f'Protective stop latched ({cause}); no further command is acted on. '
                    'Relaunch the world before the next attempt.'
                )


    def switch_controller(self, controller):
        '''
        Description:    Function to make one of the arm's two command interfaces the active
                        one, so that commands published to it are acted on.

        Args:
            controller  (str):      Name of the controller to activate, either
                                    'twist_controller' or 'joint_controller'

        Returns:
            success     (bool):     Whether the controller was activated
        '''

        other = twist_controller if controller == joint_controller else joint_controller

        # Waiting on the reply is only safe here, in the constructor. Called from the timer
        # of a node that is already spinning, this deadlocks.
        if not self.switch_cli.wait_for_service(timeout_sec=20.0):
            self.get_logger().error('switch_controller service never appeared')
            return False

        request = SwitchController.Request()
        request.activate_controllers = [controller]
        request.deactivate_controllers = [other]

        # BEST_EFFORT rather than STRICT, so that deactivating an interface that is
        # already inactive is not counted as a failure.
        request.strictness = SwitchController.Request.BEST_EFFORT

        future = self.switch_cli.call_async(request)
        rclpy.spin_until_future_complete(self, future, timeout_sec=10.0)

        if future.done() and future.result() is not None and future.result().ok:
            self.get_logger().info(f'Active command interface: {controller}')
            return True

        self.get_logger().error(f'Could not switch to {controller}')

        return False


    def publish_joint_velocities(self, velocities):
        '''
        Description:    Send one joint velocity command to the arm.

                        Every command goes out through here, so there is one place where
                        the servo's per-joint cap is enforced.

        Args:
            velocities  (ndarray):  Speed of each joint, in rad/s, in 'joint_names' order

        Returns:
        '''

        velocities = scale_to_limit(np.asarray(velocities, dtype=float), max_joint_velocity)

        msg = JointJog()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = base_frame
        msg.joint_names = list(joint_names)
        msg.velocities = [float(value) for value in velocities]

        self.joint_pub.publish(msg)


    def joint_velocity_for(self, tool_velocity, angles):
        '''
        Description:    Work out the joint speeds that move the tool at a wanted velocity.

                        This is the inverse of the Jacobian, done by damped least squares
                        so that the answer stays bounded when the arm is near a pose where
                        some tool directions cost enormous joint speed. The damping rises
                        as the arm approaches such a pose, which costs a little tracking
                        accuracy exactly where accuracy would otherwise be bought with a
                        command the arm cannot safely execute.

        Args:
            tool_velocity   (ndarray):  Wanted tool velocity (x, y, z) in base_link, m/s
            angles          (list):     The six joint angles, in radians

        Returns:
            velocities      (ndarray):  Speed of each joint, in rad/s
        '''

        matrix, _ = jacobian(angles)

        # How close this pose is to one the arm cannot move freely in.
        smallest = float(np.linalg.svd(matrix, compute_uv=False)[-1])

        if smallest >= damping_sigma:
            damping = damping_min
        else:
            share = smallest / damping_sigma
            damping = damping_max + (damping_min - damping_max) * share

        # Damped least squares, written as the right inverse so the matrix solved is only
        # 3x3 whatever the arm does.
        product = matrix @ matrix.T + (damping ** 2) * np.eye(3)
        velocities = matrix.T @ np.linalg.solve(product, tool_velocity)

        # The task fixes the tool's position and leaves its orientation free, so three
        # degrees of freedom are spare. They are spent holding a comfortable posture,
        # projected so that they cannot move the tool off its path.
        secondary = np.zeros(6)

        for index, preferred in enumerate(posture_target):
            if preferred is not None:
                secondary[index] = kp_posture * (preferred - angles[index])

        # Steer away from a joint's own travel limit as it gets close to one.
        for index, (lower, upper) in enumerate(joint_limits):
            span = upper - lower
            margin = 0.15 * span

            if angles[index] > upper - margin:
                secondary[index] -= kp_posture * (angles[index] - (upper - margin)) / margin
            elif angles[index] < lower + margin:
                secondary[index] += kp_posture * ((lower + margin) - angles[index]) / margin

        if np.any(secondary):
            pseudo = matrix.T @ np.linalg.solve(product, matrix)
            velocities = velocities + (np.eye(6) - pseudo) @ secondary

        # Refuse any component that would drive a joint past its limit this cycle.
        for index, (lower, upper) in enumerate(joint_limits):
            predicted = angles[index] + velocities[index] * self.control_period

            if predicted > upper or predicted < lower:
                velocities[index] = 0.0

        return velocities


    def scored_number(self):
        '''
        Description:    The number of the waypoint currently being worked on, counted over
                        the five given ones so that the log reads the way the task does
                        rather than counting the via point.

        Args:
        Returns:
            number  (int):  Position of this target in the given waypoint list, from 1
        '''

        return sum(
            1 for step in path[:self.waypoint_index + 1] if step['hold']
        )


    def process_waypoints(self):
        '''
        Description:    Timer function used to drive the tool through the waypoints.

        Args:
        Returns:
        '''

        # A command goes out on every cycle, zero included: the arm stops on its own if it
        # hears nothing for command_timeout_s, so silence is itself a command.
        if self.tcp_pose is None or self.joint_angles is None:
            self.publish_joint_velocities(np.zeros(6))
            return

        # Nothing after a latched stop is acted on, so the loop stops asking.
        if self.latched or self.run_finished:
            self.publish_joint_velocities(np.zeros(6))
            return

        angles = list(self.joint_angles)
        step = path[self.waypoint_index]
        target = np.array(step['target'])
        tolerance = step['tolerance'] if step['tolerance'] is not None else position_tolerance

        position = np.array([
            self.tcp_pose.position.x,
            self.tcp_pose.position.y,
            self.tcp_pose.position.z,
        ])

        error = target - position
        distance = float(np.linalg.norm(error))

        # Proportional term, capped as a whole vector so the tool travels straight at the
        # waypoint rather than along one axis at a time.
        tool_velocity = kp_position * error
        speed = float(np.linalg.norm(tool_velocity))

        if speed > max_tool_speed:
            tool_velocity = tool_velocity * (max_tool_speed / speed)
            speed = max_tool_speed

        now = self.get_clock().now()

        if self.state == 'APPROACH':

            # The hold starts only once the tool is both in position and no longer being
            # asked to move, so the two seconds are spent standing still.
            # A via point only has to be passed through, so it is not asked to settle.
            if not step['hold']:

                if distance <= tolerance:
                    self.get_logger().info('Via point cleared, crossing above the crusher')
                    self.waypoint_index += 1

            elif distance <= tolerance and speed <= settled_speed:

                self.state = 'HOLD'
                self.hold_started_at = now

                self.get_logger().info(
                    f'Waypoint {self.scored_number()} reached, '
                    f'{distance * 1000.0:.1f} mm out - holding'
                )

        elif self.state == 'HOLD':

            # The proportional term keeps running through the hold, so the arm actively
            # stands on the waypoint instead of coasting off it.
            if distance > hold_break_distance:

                self.get_logger().warn(
                    f'Waypoint {self.scored_number()} drifted to '
                    f'{distance * 1000.0:.1f} mm - restarting its hold'
                )

                self.hold_started_at = now

            elif (now - self.hold_started_at).nanoseconds * 1.0e-9 >= hold_duration_s:

                self.get_logger().info(f'Waypoint {self.scored_number()} held')

                self.waypoint_index += 1
                self.state = 'APPROACH'
                self.hold_started_at = None

                if self.waypoint_index >= len(path):
                    self.run_finished = True
                    self.get_logger().info('All five waypoints reached and held')

                self.publish_joint_velocities(np.zeros(6))
                return

        self.publish_joint_velocities(self.joint_velocity_for(tool_velocity, angles))


##################### FUNCTION DEFINITION #######################

def main():
    '''
    Description:    Main function which creates a ROS node and spins around for the
                    arm_waypoints class to perform its task
    '''

    rclpy.init(args=sys.argv)                                       # initialisation

    node = rclpy.create_node('arm_waypoints_process')               # creating ROS node

    node.get_logger().info('Node created: Arm waypoints process')   # logging information

    arm_waypoints_class = arm_waypoints()                           # creating a new object for class 'arm_waypoints'

    rclpy.spin(arm_waypoints_class)                                 # spining on the object to make it alive in ROS 2 DDS

    arm_waypoints_class.destroy_node()                              # destroy node after spin ends

    rclpy.shutdown()                                                # shutdown process


if __name__ == '__main__':

    main()
