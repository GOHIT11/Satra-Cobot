#!/usr/bin/env python3

'''
*****************************************************************************************
*
*               ===============================================
*                           StrataCobot (SC) Theme (eYRC 2026-27)
*               ===============================================
*
*  This script implements Task 2A perception for StrataCobot (SC) Theme (eYRC 2026-27).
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
# Filename:         task2A_perception.py
# Functions:        [ detect_ores, ore_tf.__init__, ore_tf.depthimagecb, ore_tf.colorimagecb,
#                     ore_tf.caminfocb, ore_tf.assign_ore_ids, ore_tf.process_image, main ]
# Nodes:            Publishing Topics  - [ /tf ]
#                   Subscribing Topics - [ /camera/camera/color/image_raw,
#                                          /camera/camera/aligned_depth_to_color/image_raw,
#                                          /camera/camera/color/camera_info ]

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


##################### TASK CONSTANTS #######################

ore_types = ['azurite_ore', 'malachite_ore', 'vanadinite_ore']

color_topic = '/camera/camera/color/image_raw'
depth_topic = '/camera/camera/aligned_depth_to_color/image_raw'
camera_info_topic = '/camera/camera/color/camera_info'

base_frame = 'base_link'
optical_frame = 'camera_color_optical_frame'

color_ranges = {
    'azurite_ore':    ((95, 180, 60), (120, 255, 255)),
    'malachite_ore':  ((60, 180, 60), (90, 255, 255)),
    'vanadinite_ore': ((0, 195, 60), (25, 255, 255)),
}

min_ore_area = 100


##################### FUNCTION DEFINITIONS #######################

def detect_ores(image):
    '''
    Detect the ores present on the conveyor in a colour image frame.
    '''
    center_ore_list = []
    ore_type_list = []
    contour_list = []

    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    kernel = np.ones((5, 5), np.uint8)

    for ore_type, (lower, upper) in color_ranges.items():
        mask = cv2.inRange(hsv, np.array(lower), np.array(upper))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        valid_contours = [
            c for c in contours
            if cv2.contourArea(c) >= min_ore_area
        ]

        valid_contours.sort(key=cv2.contourArea, reverse=True)
        valid_contours = valid_contours[:4]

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


##################### CLASS DEFINITION #######################

class ore_tf(Node):
    '''
    Class to detect the four ores on the conveyor and broadcast
    transforms on /tf with parent base_link.
    '''

    def __init__(self):
        super().__init__(
            'ore_tf_publisher',
            parameter_overrides=[rclpy.parameter.Parameter(
                'use_sim_time', rclpy.Parameter.Type.BOOL, True)])

        self.color_cam_sub = self.create_subscription(Image, color_topic, self.colorimagecb, 10)
        self.depth_cam_sub = self.create_subscription(Image, depth_topic, self.depthimagecb, 10)
        self.cam_info_sub = self.create_subscription(CameraInfo, camera_info_topic, self.caminfocb, 10)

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
        self.total_ores_locked = False
        self.get_logger().info('Task 2A Perception node initialized.')

    def depthimagecb(self, data):
        try:
            depth = self.bridge.imgmsg_to_cv2(data, desired_encoding='passthrough')
            if depth.dtype == np.uint16:
                depth = depth.astype(np.float32) / 1000.0
            else:
                depth = depth.astype(np.float32)

            depth[~np.isfinite(depth)] = 0.0
            depth[depth < 0.0] = 0.0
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
        if not detections:
            return []

        if ore_type not in self.ore_tracks:
            ordered = sorted(detections, key=lambda item: (item[1], item[0]))
            self.ore_tracks[ore_type] = {}
            labelled = []
            for idx, item in enumerate(ordered):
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
                tracks[new_id] = (cX, cY)
                taken.add(new_id)
                labelled.append((new_id, cX, cY, contour))

        return labelled

    def process_image(self):
        if self.cv_image is None or self.depth_image is None or self.cam_info is None:
            return

        frame = self.cv_image.copy()
        depth_image = self.depth_image

        center_ore_list, ore_type_list, contour_list = detect_ores(frame)

        fx = float(self.cam_info.k[0])
        fy = float(self.cam_info.k[4])
        cx = float(self.cam_info.k[2])
        cy = float(self.cam_info.k[5])

        by_type = {ore_type: [] for ore_type in ore_types}
        for (cX, cY), ore_type, contour in zip(center_ore_list, ore_type_list, contour_list):
            by_type[ore_type].append((cX, cY, contour))

        for ore_type in ore_types:
            for ore_id, u, v, contour in self.assign_ore_ids(ore_type, by_type[ore_type]):
                ore_name = f'{ore_type}_{ore_id}'

                face = np.zeros(depth_image.shape, np.uint8)
                cv2.drawContours(face, [contour], -1, 255, -1)
                face = cv2.erode(face, np.ones((3, 3), np.uint8))

                rows, cols = np.nonzero((face > 0) & np.isfinite(depth_image) & (depth_image > 0.0))
                if rows.size < 6:
                    continue

                face_depth = depth_image[rows, cols]
                low, high = np.percentile(face_depth, [10.0, 90.0])
                keep = (face_depth >= low) & (face_depth <= high)
                if not np.any(keep):
                    continue

                cols = cols[keep]
                rows = rows[keep]
                face_depth = face_depth[keep]

                point_in_camera = PointStamped()
                point_in_camera.header.stamp = self.get_clock().now().to_msg()
                point_in_camera.header.frame_id = optical_frame
                point_in_camera.point.x = float(np.mean((cols - cx) * face_depth / fx))
                point_in_camera.point.y = float(np.mean((rows - cy) * face_depth / fy))
                point_in_camera.point.z = float(np.mean(face_depth))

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

                # CONVEYOR REGION FILTER:
                # The 4 ores must be on the conveyor surface in base_link coordinates:
                if not (-0.55 <= position[0] <= 0.15 and -0.95 <= position[1] <= -0.45 and -0.15 <= position[2] <= 0.05):
                    continue

                if ore_name in self.ore_positions:
                    position = 0.7 * self.ore_positions[ore_name] + 0.3 * position

                self.ore_positions[ore_name] = position

        # Once exactly 4 valid conveyor ores are found, lock the list
        if len(self.ore_positions) == 4 and not self.total_ores_locked:
            self.total_ores_locked = True
            self.get_logger().info(f'Locked 4 valid conveyor ores: {list(self.ore_positions.keys())}')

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
            t.transform.rotation.x = 0.0
            t.transform.rotation.y = 0.0
            t.transform.rotation.z = 0.0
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
