#!/usr/bin/env python3

'''
*****************************************************************************************
*
*               ===============================================
*                           StrataCobot (SC) Theme (eYRC 2026-27)
*               ===============================================
*
*  This script implements Task 3B perception for StrataCobot (SC) Theme (eYRC 2026-27).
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
# Filename:         task3B_perception.py
# Functions:        [ detect_ores, detect_package, ore_tf.__init__,
#                     ore_tf.depthimagecb, ore_tf.colorimagecb, ore_tf.caminfocb,
#                     ore_tf.readycb, ore_tf.pickedcb, ore_tf.assign_ore_ids,
#                     ore_tf.update_ore_sample, ore_tf.process_package,
#                     ore_tf.process_image, main ]
# Nodes:            Publishing Topics  - [ /tf ]
#                   Subscribing Topics - [ /camera/camera/color/image_raw,
#                                          /camera/camera/aligned_depth_to_color/image_raw,
#                                          /camera/camera/color/camera_info,
#                                          /task3b/ebot_ready_for_pickup,
#                                          /task3b/package_picked ]

import rclpy
import sys
import cv2
import math
import tf2_ros
import numpy as np
from rclpy.node import Node
from cv_bridge import CvBridge, CvBridgeError
from geometry_msgs.msg import TransformStamped, PointStamped
from tf2_geometry_msgs import do_transform_point
from sensor_msgs.msg import CameraInfo, Image
from std_msgs.msg import Bool
from rclpy.qos import QoSProfile, QoSDurabilityPolicy, QoSReliabilityPolicy, QoSHistoryPolicy


##################### TASK CONSTANTS #######################

ore_types = ['azurite_ore', 'malachite_ore', 'vanadinite_ore']

color_topic = '/camera/camera/color/image_raw'
depth_topic = '/camera/camera/aligned_depth_to_color/image_raw'
camera_info_topic = '/camera/camera/color/camera_info'

ebot_ready_topic = '/task3b/ebot_ready_for_pickup'
package_picked_topic = '/task3b/package_picked'

base_frame = 'base_link'
optical_frame = 'camera_color_optical_frame'

# Broadened slightly on S/V lower bounds to tolerate Task 3B RGB sensor noise
# after 5x5 Gaussian pre-filtering, while keeping hue ranges non-overlapping.
color_ranges = {
    'azurite_ore':    ((92, 165, 110), (125, 255, 255)),
    'malachite_ore':  ((55, 165, 110), (91, 255, 255)),
    'vanadinite_ore': ((0, 195, 150), (22, 255, 255)),
}

min_ore_area = 75

# ore_package: dark box with purple faces, resting on the eBot deck in front of the arm.
package_frame = 'ore_package'
package_hsv = ((122, 60, 35), (174, 255, 255))
min_package_area = 55
package_half_height = 0.038   # model origin sits mid-height of the 0.0762 m box

# Conveyor surface bounds in base_link (x, y, z)
CONVEYOR_X = (-0.60, 0.20)
CONVEYOR_Y = (-0.95, -0.45)
CONVEYOR_Z = (-0.10, 0.05)

# eBot deck bounds in base_link when eBot is stationary at (0.0, 1.9, 0.0)
DECK_X = (0.48, 0.88)
DECK_Y = (-0.22, 0.22)
DECK_Z = (0.12, 0.36)


##################### FUNCTION DEFINITIONS #######################

def detect_ores(image):
    '''
    Detect the ores present on the conveyor in a colour image frame.
    Uses Gaussian smoothing + morphological open/close to suppress Task 3B sensor noise.
    '''
    center_ore_list = []
    ore_type_list = []
    contour_list = []

    smoothed = cv2.GaussianBlur(image, (5, 5), 0)
    hsv = cv2.cvtColor(smoothed, cv2.COLOR_BGR2HSV)
    kernel_open = np.ones((3, 3), np.uint8)
    kernel_close = np.ones((5, 5), np.uint8)

    for ore_type, (lower, upper) in color_ranges.items():
        mask = cv2.inRange(hsv, np.array(lower), np.array(upper))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel_open)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel_close)

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        valid_contours = [
            c for c in contours
            if cv2.contourArea(c) >= min_ore_area
        ]

        valid_contours.sort(key=cv2.contourArea, reverse=True)

        for contour in valid_contours:
            M = cv2.moments(contour)
            if M['m00'] == 0:
                continue

            cX = int(M['m10'] / M['m00'])
            cY = int(M['m01'] / M['m00'])

            center_ore_list.append((cX, cY))
            ore_type_list.append(ore_type)
            contour_list.append(contour)

    return center_ore_list, ore_type_list, contour_list


def detect_package(image):
    '''
    Detect the purple faces of ore_package. Returns (centroid, contour) of the largest
    blob, or None.
    '''
    smoothed = cv2.GaussianBlur(image, (5, 5), 0)
    hsv = cv2.cvtColor(smoothed, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, np.array(package_hsv[0]), np.array(package_hsv[1]))
    kernel = np.ones((3, 3), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contours = [c for c in contours if cv2.contourArea(c) >= min_package_area]
    if not contours:
        return None
    contour = max(contours, key=cv2.contourArea)
    M = cv2.moments(contour)
    if M['m00'] == 0:
        return None
    return (int(M['m10'] / M['m00']), int(M['m01'] / M['m00'])), contour


##################### CLASS DEFINITION #######################

class ore_tf(Node):
    '''
    Class to detect the four ores on the conveyor and the ore_package on the eBot deck,
    broadcasting noise-filtered transforms on /tf with parent base_link.
    '''

    def __init__(self):
        super().__init__(
            'ore_tf_publisher',
            parameter_overrides=[rclpy.parameter.Parameter(
                'use_sim_time', rclpy.Parameter.Type.BOOL, True)])

        latched = QoSProfile(
            depth=1,
            history=QoSHistoryPolicy.KEEP_LAST,
            reliability=QoSReliabilityPolicy.RELIABLE,
            durability=QoSDurabilityPolicy.TRANSIENT_LOCAL)

        self.color_cam_sub = self.create_subscription(Image, color_topic, self.colorimagecb, 10)
        self.depth_cam_sub = self.create_subscription(Image, depth_topic, self.depthimagecb, 10)
        self.cam_info_sub  = self.create_subscription(CameraInfo, camera_info_topic, self.caminfocb, 10)

        self.ready_sub  = self.create_subscription(Bool, ebot_ready_topic, self.readycb, latched)
        self.picked_sub = self.create_subscription(Bool, package_picked_topic, self.pickedcb, latched)

        self.ebot_ready = False
        self.package_picked = False

        image_processing_rate = 0.1  # 10 Hz
        self.bridge = CvBridge()
        self.tf_buffer = tf2_ros.buffer.Buffer()
        self.listener = tf2_ros.TransformListener(self.tf_buffer, self)
        self.br = tf2_ros.TransformBroadcaster(self)
        self.timer = self.create_timer(image_processing_rate, self.process_image)

        self.cv_image = None
        self.depth_image = None
        self.cam_info = None

        self.ore_tracks = {}
        self.ore_positions = {}
        self.ore_sample_buffers = {}
        self.lock_frames = 0
        self.total_ores_locked = False

        # Package state
        self.package_position = None
        self.package_samples = []
        self.package_locked = False

        self.get_logger().info('Task 3B Perception node initialized.')

    def readycb(self, msg):
        self.ebot_ready = msg.data

    def pickedcb(self, msg):
        self.package_picked = msg.data

    def depthimagecb(self, data):
        try:
            depth = self.bridge.imgmsg_to_cv2(data, desired_encoding='passthrough')
            if depth.dtype == np.uint16:
                depth = depth.astype(np.float32) / 1000.0
            else:
                depth = depth.astype(np.float32)

            depth[~np.isfinite(depth)] = 0.0
            depth[(depth < 0.15) | (depth > 2.50)] = 0.0
            self.depth_image = depth

        except CvBridgeError as e:
            self.get_logger().error(f'Depth image conversion failed: {e}')

    def colorimagecb(self, data):
        try:
            self.cv_image = self.bridge.imgmsg_to_cv2(data, desired_encoding='bgr8')
        except CvBridgeError as e:
            self.get_logger().error(f'Color image conversion failed: {e}')

    def caminfocb(self, data):
        self.cam_info = data

    def assign_ore_ids(self, ore_type, detections):
        '''
        Assign instance ID 1 or 2 per ore type. Never exceed 2.
        '''
        if not detections:
            return []

        if ore_type not in self.ore_tracks:
            ordered = sorted(detections, key=lambda item: (item[1], item[0]))
            self.ore_tracks[ore_type] = {}
            labelled = []
            for idx, item in enumerate(ordered[:2]):
                ore_id = idx + 1
                self.ore_tracks[ore_type][ore_id] = (item[0], item[1])
                labelled.append((ore_id, item[0], item[1], item[2]))
            return labelled

        tracks = self.ore_tracks[ore_type]
        labelled = []
        taken = set()

        for cX, cY, contour in sorted(detections, key=lambda item: (item[1], item[0])):
            free = [ore_id for ore_id in tracks if ore_id not in taken]
            if free:
                ore_id = min(
                    free,
                    key=lambda k: math.hypot(cX - tracks[k][0], cY - tracks[k][1])
                )
                taken.add(ore_id)
                tracks[ore_id] = (cX, cY)
                labelled.append((ore_id, cX, cY, contour))
            elif not self.total_ores_locked:
                new_id = len(tracks) + 1
                if new_id <= 2:
                    tracks[new_id] = (cX, cY)
                    taken.add(new_id)
                    labelled.append((new_id, cX, cY, contour))

        return labelled

    def update_ore_sample(self, ore_name, position):
        '''
        Maintain a temporal sliding buffer of 3D positions per ore and compute
        the coordinate-wise median after rejecting spatial outliers.
        '''
        buf = self.ore_sample_buffers.setdefault(ore_name, [])
        if len(buf) >= 3:
            med = np.median(np.array(buf), axis=0)
            if float(np.linalg.norm(position - med)) > 0.045:
                # Reject isolated noisy depth spike
                return
        buf.append(position)
        if len(buf) > 10:
            buf.pop(0)
        self.ore_positions[ore_name] = np.median(np.array(buf), axis=0)

    def process_package(self, frame, depth_image, fx, fy, cx, cy):
        '''
        Locate ore_package from its purple faces when resting on the stationary eBot deck.
        Checks all candidate purple contours (largest-first) against 3D deck bounds.
        '''
        if self.package_picked or self.package_locked:
            return

        if not self.ebot_ready:
            return

        smoothed = cv2.GaussianBlur(frame, (5, 5), 0)
        hsv = cv2.cvtColor(smoothed, cv2.COLOR_BGR2HSV)
        mask = cv2.inRange(hsv, np.array(package_hsv[0]), np.array(package_hsv[1]))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        contours = sorted(
            [c for c in contours if cv2.contourArea(c) >= min_package_area],
            key=cv2.contourArea,
            reverse=True,
        )
        if not contours:
            return

        try:
            tf = self.tf_buffer.lookup_transform(base_frame, optical_frame, rclpy.time.Time())
        except Exception:
            return

        for contour in contours:
            face = np.zeros(depth_image.shape, np.uint8)
            cv2.drawContours(face, [contour], -1, 255, -1)
            face = cv2.erode(face, np.ones((3, 3), np.uint8))
            rows, cols = np.nonzero((face > 0) & np.isfinite(depth_image) & (depth_image > 0.20))
            if rows.size < 8:
                continue
            face_depth = depth_image[rows, cols]
            low, high = np.percentile(face_depth, [10.0, 45.0])   # top surface with outlier trim
            keep = (face_depth >= low) & (face_depth <= high)
            if np.count_nonzero(keep) < 5:
                keep = face_depth <= np.percentile(face_depth, 40.0)
            rows, cols, face_depth = rows[keep], cols[keep], face_depth[keep]

            point_in_camera = PointStamped()
            point_in_camera.header.stamp = self.get_clock().now().to_msg()
            point_in_camera.header.frame_id = optical_frame
            point_in_camera.point.x = float(np.median((cols - cx) * face_depth / fx))
            point_in_camera.point.y = float(np.median((rows - cy) * face_depth / fy))
            point_in_camera.point.z = float(np.median(face_depth))
            try:
                p = do_transform_point(point_in_camera, tf).point
            except Exception:
                continue

            if not (DECK_X[0] <= p.x <= DECK_X[1] and
                    DECK_Y[0] <= p.y <= DECK_Y[1] and
                    DECK_Z[0] <= p.z <= DECK_Z[1]):
                continue

            pos = np.array([p.x, p.y, p.z])
            if len(self.package_samples) >= 3:
                med = np.median(np.array(self.package_samples), axis=0)
                if float(np.linalg.norm(pos - med)) > 0.05:
                    return
            self.package_samples.append(pos)
            if len(self.package_samples) >= 8:
                self.package_position = np.median(np.array(self.package_samples[-8:]), axis=0)
                self.package_locked = True
                self.get_logger().info(
                    f'Locked ore_package on deck at base_link ({self.package_position[0]:.3f}, '
                    f'{self.package_position[1]:.3f}, {self.package_position[2]:.3f})')
            else:
                self.package_position = np.median(np.array(self.package_samples), axis=0)
            return

    def process_image(self):
        if self.cv_image is None or self.depth_image is None or self.cam_info is None:
            return

        frame = self.cv_image.copy()
        depth_image = self.depth_image

        fx = float(self.cam_info.k[0])
        fy = float(self.cam_info.k[4])
        cx = float(self.cam_info.k[2])
        cy = float(self.cam_info.k[5])

        if not self.total_ores_locked:
            center_ore_list, ore_type_list, contour_list = detect_ores(frame)
            valid_by_type = {ore_type: [] for ore_type in ore_types}

            for (cX, cY), ore_type, contour in zip(center_ore_list, ore_type_list, contour_list):
                face = np.zeros(depth_image.shape, np.uint8)
                cv2.drawContours(face, [contour], -1, 255, -1)
                face = cv2.erode(face, np.ones((3, 3), np.uint8))

                rows, cols = np.nonzero((face > 0) & np.isfinite(depth_image) & (depth_image > 0.20))
                if rows.size < 6:
                    continue

                face_depth = depth_image[rows, cols]
                low, high = np.percentile(face_depth, [20.0, 80.0])
                keep = (face_depth >= low) & (face_depth <= high)
                if not np.any(keep):
                    continue

                cols = cols[keep]
                rows = rows[keep]
                face_depth = face_depth[keep]

                point_in_camera = PointStamped()
                point_in_camera.header.stamp = self.get_clock().now().to_msg()
                point_in_camera.header.frame_id = optical_frame
                point_in_camera.point.x = float(np.median((cols - cx) * face_depth / fx))
                point_in_camera.point.y = float(np.median((rows - cy) * face_depth / fy))
                point_in_camera.point.z = float(np.median(face_depth))

                try:
                    tf = self.tf_buffer.lookup_transform(
                        base_frame,
                        optical_frame,
                        rclpy.time.Time()
                    )
                    point_in_base = do_transform_point(point_in_camera, tf)
                except Exception:
                    continue

                position = np.array([
                    float(point_in_base.point.x),
                    float(point_in_base.point.y),
                    float(point_in_base.point.z),
                ])

                # CONVEYOR REGION FILTER BEFORE ID ASSIGNMENT:
                if not (CONVEYOR_X[0] <= position[0] <= CONVEYOR_X[1] and
                        CONVEYOR_Y[0] <= position[1] <= CONVEYOR_Y[1] and
                        CONVEYOR_Z[0] <= position[2] <= CONVEYOR_Z[1]):
                    continue

                # Deduplicate contours belonging to the same physical ore (< 0.08 m in 3D)
                if any(float(np.linalg.norm(position - prev_pos)) < 0.08
                       for _, _, prev_pos in valid_by_type[ore_type]):
                    continue

                valid_by_type[ore_type].append((cX, cY, position))

            total_conveyor = sum(len(v) for v in valid_by_type.values())
            if total_conveyor == 4 and all(len(v) <= 2 for v in valid_by_type.values()):
                for ore_type in ore_types:
                    ordered = sorted(valid_by_type[ore_type], key=lambda item: (item[1], item[0]))
                    for idx, (u, v, position) in enumerate(ordered[:2]):
                        ore_name = f'{ore_type}_{idx + 1}'
                        self.update_ore_sample(ore_name, position)
                self.lock_frames += 1
                if len(self.ore_positions) == 4 and self.lock_frames >= 8:
                    self.total_ores_locked = True
                    self.get_logger().info(f'Locked 4 valid conveyor ores: {list(self.ore_positions.keys())}')
            else:
                for ore_type in ore_types:
                    for ore_id, u, v, position in self.assign_ore_ids(ore_type, valid_by_type[ore_type]):
                        ore_name = f'{ore_type}_{ore_id}'
                        self.update_ore_sample(ore_name, position)
                if len(self.ore_positions) == 4:
                    self.lock_frames += 1
                    if self.lock_frames >= 8:
                        self.total_ores_locked = True
                        self.get_logger().info(f'Locked 4 valid conveyor ores: {list(self.ore_positions.keys())}')

        self.process_package(frame, depth_image, fx, fy, cx, cy)

        # Broadcast transforms on /tf
        now = self.get_clock().now().to_msg()

        for ore_name, position in self.ore_positions.items():
            t = TransformStamped()
            t.header.stamp = now
            t.header.frame_id = base_frame
            t.child_frame_id = ore_name
            t.transform.translation.x = float(position[0])
            t.transform.translation.y = float(position[1])
            t.transform.translation.z = float(position[2])
            t.transform.rotation.w = 1.0
            self.br.sendTransform(t)

        if self.package_position is not None and not self.package_picked:
            t = TransformStamped()
            t.header.stamp = now
            t.header.frame_id = base_frame
            t.child_frame_id = package_frame
            t.transform.translation.x = float(self.package_position[0])
            t.transform.translation.y = float(self.package_position[1])
            t.transform.translation.z = float(self.package_position[2])
            t.transform.rotation.w = 1.0
            self.br.sendTransform(t)


def main(args=None):
    if args is None:
        args = sys.argv
    if '--ros-args' not in args:
        args = list(args) + ['--ros-args', '-p', 'use_sim_time:=true']
    rclpy.init(args=args)
    node = ore_tf()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
