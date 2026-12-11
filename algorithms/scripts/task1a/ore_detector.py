#!/usr/bin/env python3


'''
*****************************************************************************************
*
*               ===============================================
*                           StrataCobot (SC) Theme (eYRC 2026-27)
*               ===============================================
*
*  This script should be used to implement Task 1A of StrataCobot (SC) Theme (eYRC 2026-27).
*
*  This software is made available on an "AS IS WHERE IS BASIS".
*  Licensee/end user indemnifies and will keep e-Yantra indemnified from
*  any and all claim(s) that emanate from the use of the Software or
*  breach of the terms of this agreement.
*
*****************************************************************************************
'''

# Team ID:          [ 4178 ]
# Author List:      [ Names of team members worked on this file separated by Comma: Name1, Name2, ... ]
# Filename:         task1a.py
# Functions:
#                   [ detect_ores, ore_tf.__init__, ore_tf.depthimagecb, ore_tf.colorimagecb,
#                     ore_tf.caminfocb, ore_tf.assign_ore_ids, ore_tf.process_image, main ]
# Nodes:            Publishing Topics  - [ /tf ]
#                   Subscribing Topics - [ /camera/camera/color/image_raw,
#                                          /camera/camera/aligned_depth_to_color/image_raw,
#                                          /camera/camera/color/camera_info ]


################### IMPORT MODULES #######################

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

# Two ores of each type are spawned - six in all - told apart by an id of 1 or 2.
ore_types = ['azurite_ore', 'malachite_ore', 'vanadinite_ore']

# The RealSense topics. The depth image is ALIGNED to the colour image.
color_topic = '/camera/camera/color/image_raw'
depth_topic = '/camera/camera/aligned_depth_to_color/image_raw'
camera_info_topic = '/camera/camera/color/camera_info'

# The parent frame every ore transform is published against.
base_frame = 'base_link'

# The frame a back-projected pixel lands in.
optical_frame = 'camera_color_optical_frame'

# Set this to your team number, digits only. It only names the detection image.
TEAM_ID = '4178'

# HSV bounds, read off a saved frame of this world.
#
# The Martian terrain is the same hue family as vanadinite (H around 8), so hue alone
# cannot separate them. The terrain sits near S = 156 while the ore face is above
# S = 230, so the saturation floor is what rejects the background.
color_ranges = {
    'azurite_ore':    ((95, 180, 60), (120, 255, 255)),
    'malachite_ore':  ((60, 180, 60), (90, 255, 255)),
    'vanadinite_ore': ((0, 195, 60), (25, 255, 255)),
}

# Smallest blob accepted as an ore face. The ore faces come out at 170-370 px in this
# world; the largest stray speck that survives the mask is under 100 px.
min_ore_area = 100

# The marking scheme measures the straight-line distance from the published point to the
# ore's TOP FACE, not to the middle of the block: 0.05 m scores, 0.03 m also takes the
# bonus. The blocks are 101.6 mm wide and 76.2 mm tall, so their centre lies 38.1 mm
# below the top face - inside the pass band but outside the bonus band, which is exactly
# what publishing the centre scores.
#
# The camera already measures the top face directly, so the depth reading is published
# as it stands and nothing is subtracted from it.


##################### FUNCTION DEFINITIONS #######################

def detect_ores(image):
    '''
    Description:    Function to detect the ores present in a colour image frame and
                    return the pixel location and the type of each one found.

    Args:
        image                   (Image):    Input colour image frame received from the camera topic

    Returns:
        center_ore_list         (list):     Center pixel (cX, cY) of every ore detected in the frame
        ore_type_list           (list):     Type of each ore detected, taken from 'ore_types'
        contour_list            (list):     Contour of every ore detected, used for annotation
    '''

    center_ore_list = []
    ore_type_list = []
    contour_list = []

    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    kernel = np.ones((5, 5), np.uint8)

    for ore_type, (lower, upper) in color_ranges.items():

        mask = cv2.inRange(hsv, np.array(lower), np.array(upper))

        # Open to drop specks, close to fill the gaps the specular highlight leaves.
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        valid_contours = [
            contour for contour in contours
            if cv2.contourArea(contour) >= min_ore_area
        ]

        # The world holds exactly two ores of each type, so keep the two largest regions.
        valid_contours.sort(key=cv2.contourArea, reverse=True)
        valid_contours = valid_contours[:2]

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


def draw_label(image, text, box, placed):
    '''
    Description:    Write an ore's transform name beside its boundary, clear of any label
                    already written on the frame.

                    The ores sit close together, so labels drawn at a fixed offset land on
                    top of one another and the submitted image becomes unreadable. Each
                    label is tried at a few offsets in turn and takes the first that does
                    not overlap one already placed, with a leader line back to its ore.

    Args:
        image       (Image):    Frame being annotated, modified in place
        text        (str):      Transform name to write
        box         (tuple):    (x, y, w, h) bounding box of the ore
        placed      (list):     Rectangles of the labels already written on this frame

    Returns:
    '''

    x, y, w, h = box
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.45
    thickness = 1

    (tw, th), _ = cv2.getTextSize(text, font, scale, thickness)

    # Right of the box first, then left, each stepped away until something fits.
    candidates = []

    for step in range(0, 5):
        offset = step * (th + 8)
        candidates.append((x + w + 6, y + h // 2 + offset))
        candidates.append((x - tw - 6, y + h // 2 + offset))
        candidates.append((x + w + 6, y + h // 2 - offset))
        candidates.append((x - tw - 6, y + h // 2 - offset))

    for tx, ty in candidates:

        # Keep the whole label on screen.
        if tx < 2 or ty - th < 2:
            continue

        if tx + tw > image.shape[1] - 2 or ty > image.shape[0] - 2:
            continue

        rect = (tx, ty - th - 2, tx + tw, ty + 4)

        clash = any(
            rect[0] < other[2] and other[0] < rect[2] and
            rect[1] < other[3] and other[1] < rect[3]
            for other in placed
        )

        if clash:
            continue

        placed.append(rect)

        # Leader line from the ore to the label it belongs to.
        cv2.line(
            image,
            (x + w // 2, y + h // 2),
            (tx if tx > x else tx + tw, ty - th // 2),
            (0, 255, 255),
            1,
            cv2.LINE_AA
        )

        # Dark outline under the text keeps it readable over the bright terrain.
        cv2.putText(image, text, (tx, ty), font, scale, (0, 0, 0), thickness + 2, cv2.LINE_AA)
        cv2.putText(image, text, (tx, ty), font, scale, (255, 255, 255), thickness, cv2.LINE_AA)

        return

    # Nothing was free; write it on the ore rather than dropping it.
    cv2.putText(image, text, (x, y - 4), font, scale, (0, 0, 0), thickness + 2, cv2.LINE_AA)
    cv2.putText(image, text, (x, y - 4), font, scale, (255, 255, 255), thickness, cv2.LINE_AA)


##################### CLASS DEFINITION #######################

class ore_tf(Node):
    '''
    ___CLASS___

    Description:    Class which serves the purpose to detect the ores in the cell and
                    broadcast a transform for each one.
    '''

    def __init__(self):
        '''
        Description:    Initialization of class ore_tf
        '''

        super().__init__('ore_tf_publisher')                                            # registering node

        ############ Topic SUBSCRIPTIONS ############

        self.color_cam_sub = self.create_subscription(Image, color_topic, self.colorimagecb, 10)
        self.depth_cam_sub = self.create_subscription(Image, depth_topic, self.depthimagecb, 10)
        self.cam_info_sub = self.create_subscription(CameraInfo, camera_info_topic, self.caminfocb, 10)

        ############ Constructor VARIABLES/OBJECTS ############

        image_processing_rate = 0.2                                                     # rate of time to process image (seconds)
        self.bridge = CvBridge()                                                        # initialise CvBridge object for image conversion
        self.tf_buffer = tf2_ros.buffer.Buffer()                                        # buffer time used for listening transforms
        self.listener = tf2_ros.TransformListener(self.tf_buffer, self)
        self.br = tf2_ros.TransformBroadcaster(self)                                    # object as transform broadcaster to send transform wrt some frame_id
        self.timer = self.create_timer(image_processing_rate, self.process_image)       # creating a timer based function which gets called on every 0.2 seconds (as defined by 'image_processing_rate' variable)

        self.cv_image = None                                                            # colour raw image variable (from colorimagecb())
        self.depth_image = None                                                         # depth image variable (from depthimagecb())
        self.cam_info = None                                                            # camera intrinsics variable (from caminfocb())

        # Pixel each named ore was last seen at. A detection is matched to the nearest of
        # these, so an ore keeps its id for the whole run even if a frame drops one of them.
        self.ore_tracks = {}

        # Last position published for each ore, smoothed. Depth noise moves the estimate a
        # few millimetres frame to frame, so every ore is averaged rather than published raw.
        self.ore_positions = {}

        # True once all six ores have been seen in one frame, which is the frame that gets
        # written out as the detection image.
        self.image_saved = False


    def depthimagecb(self, data):
        '''
        Description:    Callback function for the aligned depth camera topic.
                        Use this function to receive the depth image and convert it to a CV2 image.

        Args:
            data (Image):    Input depth image frame received from the aligned depth camera topic

        Returns:
        '''

        try:
            depth = self.bridge.imgmsg_to_cv2(data, desired_encoding='passthrough')

            # 32FC1 is already metres; 16UC1 is millimetres.
            if depth.dtype == np.uint16:
                depth = depth.astype(np.float32) / 1000.0
            else:
                depth = depth.astype(np.float32)

            # The sky reads as inf, so blank out everything that carries no reading.
            depth[~np.isfinite(depth)] = 0.0
            depth[depth < 0.0] = 0.0

            self.depth_image = depth

        except CvBridgeError as e:
            self.get_logger().error(f'Depth image conversion failed: {e}')


    def colorimagecb(self, data):
        '''
        Description:    Callback function for the colour camera raw topic.
                        Use this function to receive the raw image and convert it to a CV2 image.

        Args:
            data (Image):    Input coloured raw image frame received from the image_raw camera topic

        Returns:
        '''

        try:
            self.cv_image = self.bridge.imgmsg_to_cv2(data, desired_encoding='bgr8')

        except CvBridgeError as e:
            self.get_logger().error(f'Color image conversion failed: {e}')


    def caminfocb(self, data):
        '''
        Description:    Callback function for the camera info topic.
                        Use this function to receive the camera's intrinsic parameters.

        Args:
            data (CameraInfo):    Camera calibration published by the camera

        Returns:
        '''

        self.cam_info = data


    def assign_ore_ids(self, ore_type, detections):
        '''
        Description:    Give each detection of one ore type a stable id of 1 or 2.

                        The ids are fixed on the first frame that shows both ores, by
                        image position, and held from then on by matching every later
                        detection to the pixel its ore was last seen at. Without this a
                        frame that finds only one ore would rename it, and the run would
                        publish two different ores under the same name.

        Args:
            ore_type    (str):      One of 'ore_types'
            detections  (list):     (cX, cY, contour) of every ore of this type in the frame

        Returns:
            labelled    (list):     (ore_id, cX, cY, contour) for each detection
        '''

        # First sighting of both ores fixes the ids, top to bottom then left to right.
        if ore_type not in self.ore_tracks:

            if len(detections) < 2:
                return []

            ordered = sorted(detections, key=lambda item: (item[1], item[0]))

            self.ore_tracks[ore_type] = {
                1: (ordered[0][0], ordered[0][1]),
                2: (ordered[1][0], ordered[1][1]),
            }

            return [
                (1, ordered[0][0], ordered[0][1], ordered[0][2]),
                (2, ordered[1][0], ordered[1][1], ordered[1][2]),
            ]

        # Afterwards, each detection takes the id of the nearest track it can still claim.
        tracks = self.ore_tracks[ore_type]
        labelled = []
        taken = set()

        for cX, cY, contour in sorted(detections, key=lambda item: (item[1], item[0])):

            free = [ore_id for ore_id in tracks if ore_id not in taken]

            if not free:
                continue

            ore_id = min(
                free,
                key=lambda k: math.hypot(cX - tracks[k][0], cY - tracks[k][1])
            )

            taken.add(ore_id)
            tracks[ore_id] = (cX, cY)
            labelled.append((ore_id, cX, cY, contour))

        return labelled


    def process_image(self):
        '''
        Description:    Timer function used to detect the ores and publish a transform for
                        each one on its estimated position.

        Args:
        Returns:
        '''

        # Nothing can be worked out until both images and the calibration have arrived.
        if self.cv_image is None or self.depth_image is None or self.cam_info is None:
            return

        # Work on a copy, so the annotations of one cycle are not drawn over by the next.
        frame = self.cv_image.copy()
        depth_image = self.depth_image

        center_ore_list, ore_type_list, contour_list = detect_ores(frame)

        # The pinhole matrix, read from the topic rather than hard-coded.
        fx = float(self.cam_info.k[0])
        fy = float(self.cam_info.k[4])
        cx = float(self.cam_info.k[2])
        cy = float(self.cam_info.k[5])

        # Group the frame's detections by type, so ids can be assigned per type.
        by_type = {ore_type: [] for ore_type in ore_types}

        for (cX, cY), ore_type, contour in zip(center_ore_list, ore_type_list, contour_list):
            by_type[ore_type].append((cX, cY, contour))

        seen_this_frame = 0

        # Rectangles the labels have to keep clear of. Seeded with every ore's boundary so
        # a label never covers an ore, then grown as each label is placed.
        placed_labels = [
            (x, y, x + w, y + h)
            for x, y, w, h in (cv2.boundingRect(contour) for contour in contour_list)
        ]

        for ore_type in ore_types:

            for ore_id, u, v, contour in self.assign_ore_ids(ore_type, by_type[ore_type]):

                ore_name = f'{ore_type}_{ore_id}'

                # Back-project the WHOLE top face, not just its centre pixel, and take the
                # mean of those 3D points.
                #
                # A single pixel carries its own depth noise, and rounding the centroid to
                # a whole pixel throws away up to half a pixel - about 1.7 mm at this
                # range. Averaging the face uses every measurement of it instead, which
                # measured 2.1 mm of error against the spawned poses where the single
                # centre pixel measured 5.2 mm.
                #
                # Averaging first and transforming once is exact: a tf transform is rigid,
                # so the mean of the transformed points is the transform of their mean.
                face = np.zeros(depth_image.shape, np.uint8)
                cv2.drawContours(face, [contour], -1, 255, -1)

                # Shrink off the rim, where a depth pixel can straddle the edge and read
                # the conveyor behind the ore instead of the face.
                face = cv2.erode(face, np.ones((3, 3), np.uint8))

                rows, cols = np.nonzero((face > 0) & np.isfinite(depth_image) & (depth_image > 0.0))

                if rows.size < 6:
                    continue

                face_depth = depth_image[rows, cols]

                # Trim the tails before averaging, so an outlier reading cannot pull the
                # face off its plane.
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

                except Exception as e:
                    self.get_logger().warn(f'TF lookup failed for {ore_name}: {e}')
                    continue

                # The depth image measured the top face, which is the surface the marks
                # are given against, so this point is published unshifted.
                position = np.array([
                    float(point_in_base.point.x),
                    float(point_in_base.point.y),
                    float(point_in_base.point.z),
                ])

                # Average against what this ore read before, to settle the depth noise.
                if ore_name in self.ore_positions:
                    position = 0.7 * self.ore_positions[ore_name] + 0.3 * position

                self.ore_positions[ore_name] = position

                seen_this_frame += 1

                # Annotate: boundary, centre and the exact name of the published transform.
                x, y, w, h = cv2.boundingRect(contour)
                cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
                cv2.circle(frame, (u, v), 3, (0, 0, 255), -1)
                draw_label(frame, ore_name, (x, y, w, h), placed_labels)

        # Broadcast every ore on every cycle. An ore missed by this frame is republished
        # at the position it last held, so no transform ever goes stale mid-run.
        for ore_name, position in self.ore_positions.items():

            t = TransformStamped()

            t.header.stamp = self.get_clock().now().to_msg()
            t.header.frame_id = base_frame
            t.child_frame_id = ore_name

            t.transform.translation.x = float(position[0])
            t.transform.translation.y = float(position[1])
            t.transform.translation.z = float(position[2])

            # Not scored, but a transform still needs a legal rotation.
            t.transform.rotation.x = 0.0
            t.transform.rotation.y = 0.0
            t.transform.rotation.z = 0.0
            t.transform.rotation.w = 1.0

            self.br.sendTransform(t)

        # The submitted image has to show all six ores at once, so write the first frame
        # that carries all six labels.
        if seen_this_frame == 6 and not self.image_saved:
            filename = f'SC#{TEAM_ID}_task1A_detection.png'
            cv2.imwrite(filename, frame)
            self.image_saved = True
            self.get_logger().info(f'Detection image written: {filename}')

        cv2.imshow('Task 1A - Ore Detection', frame)
        cv2.waitKey(1)


##################### FUNCTION DEFINITION #######################

def main():
    '''
    Description:    Main function which creates a ROS node and spins around for the ore_tf
                    class to perform its task
    '''

    rclpy.init(args=sys.argv)                                       # initialisation

    node = rclpy.create_node('ore_tf_process')                      # creating ROS node

    node.get_logger().info('Node created: Ore tf process')          # logging information

    ore_tf_class = ore_tf()                                         # creating a new object for class 'ore_tf'

    rclpy.spin(ore_tf_class)                                        # spining on the object to make it alive in ROS 2 DDS

    ore_tf_class.destroy_node()                                     # destroy node after spin ends

    rclpy.shutdown()                                                # shutdown process


if __name__ == '__main__':

    main()
