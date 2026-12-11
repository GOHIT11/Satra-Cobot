#!/usr/bin/env python3

'''
*****************************************************************************************
*
*               ===============================================
*                           StrataCobot (SC) Theme (eYRC 2026-27)
*               ===============================================
*
*  This script implements Task 3B path planning for StrataCobot (SC) Theme (eYRC 2026-27).
*
*  Team ID:          [ 4178 ]
*  Author List:      [ eYRC Team 4178 ]
*  Filename:         task3B_planning.py
*
*****************************************************************************************
'''

import rclpy
import sys
import math
import heapq
import numpy as np
from scipy.ndimage import distance_transform_edt
from rclpy.node import Node
from rclpy.qos import QoSProfile, QoSHistoryPolicy, QoSReliabilityPolicy, QoSDurabilityPolicy
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import OccupancyGrid, Odometry, Path
from std_srvs.srv import Trigger
from std_msgs.msg import Bool

##################### TASK CONSTANTS #######################

map_topic     = '/map'
path_topic    = '/ebot_path'
odom_topic    = '/odom'
spawn_service = '/spawn_ore_package'
map_frame     = 'map'

home_pose     = (0.0, 0.0, 0.0)
ore_drop_pose = (6.0, 1.9, 0.0)
arm_pose      = (0.0, 1.9, 0.0)

ebot_ready_topic = '/task3b/ebot_ready_for_pickup'
package_picked_topic = '/task3b/package_picked'

steps = [
    (home_pose, ore_drop_pose),
    (ore_drop_pose, arm_pose),
    (arm_pose, home_pose),
]

INFLATION_RADIUS    = 0.35   # hard obstacle clearance (m); keeps (6.0, 1.9) reachable
PREFERRED_CLEARANCE = 0.80   # medial-axis soft clearance preference (m) for displaced rocks
CLEARANCE_WEIGHT    = 4.0    # soft penalty weight pushing A* toward corridor centers
LOS_SAFE_CLEARANCE  = 0.48   # string-pulling minimum clearance away from endpoints (m)
MAX_SEGMENT_LEN     = 0.70   # subdivide long segments so follower tracks path tightly (m)

ARRIVAL_DIST_M   = 0.25
ARRIVAL_YAW_RAD  = 0.12
STILL_SPEED      = 0.045     # slightly relaxed for filtered noisy odom twist
STILL_DURATION   = 0.45


def wrap_angle(angle):
    return math.atan2(math.sin(angle), math.cos(angle))


def yaw_to_quat(yaw):
    return math.sin(yaw / 2.0), math.cos(yaw / 2.0)


class ebot_planner(Node):

    def __init__(self):
        super().__init__(
            'ebot_planner_node',
            parameter_overrides=[rclpy.parameter.Parameter(
                'use_sim_time', rclpy.Parameter.Type.BOOL, True)])

        latched = QoSProfile(
            depth=1,
            history=QoSHistoryPolicy.KEEP_LAST,
            reliability=QoSReliabilityPolicy.RELIABLE,
            durability=QoSDurabilityPolicy.TRANSIENT_LOCAL)

        self.map_sub      = self.create_subscription(OccupancyGrid, map_topic,  self.mapcb,  latched)
        self.odom_sub     = self.create_subscription(Odometry,      odom_topic, self.odomcb, 10)
        self.path_pub     = self.create_publisher(Path, path_topic, latched)
        self.spawn_client = self.create_client(Trigger, spawn_service)
        self.ready_pub    = self.create_publisher(Bool, ebot_ready_topic, latched)
        self.picked_sub   = self.create_subscription(Bool, package_picked_topic, self.pickedcb, latched)
        self.package_picked = False
        self.arm_gave_up = False
        self.wait_start = None

        self.timer = self.create_timer(0.1, self.process_planning)

        self.grid     = None
        self.costmap  = None
        self.dist_m   = None
        self.map_info = None

        self.odom         = None
        self.odom_history = []
        self.still_since  = None

        self.step           = 0
        self.path_published = False
        self.ore_requested  = False
        self.ore_done       = False

        self.node_start_time = None  # set on first odom

        self.get_logger().info('Task 3B eBot planner initialised. Waiting for map and odom...')

    def pickedcb(self, msg):
        if msg.data:
            self.package_picked = True
            self.get_logger().info('Arm reports the package is off the deck.')
        else:
            self.arm_gave_up = True
            self.get_logger().warn('Arm gave up on the package; returning home anyway.')

    def mapcb(self, data):
        if self.grid is not None:
            return
        self.grid     = data
        self.map_info = data.info
        w, h, res = data.info.width, data.info.height, data.info.resolution

        self.get_logger().info(
            f'Map: {w}x{h} @ {res:.3f} m/cell '
            f'origin=({data.info.origin.position.x:.2f},{data.info.origin.position.y:.2f})')

        raw = np.frombuffer(bytes(data.data), dtype=np.int8).reshape(h, w)
        occ = raw > 50
        self.dist_m = distance_transform_edt(~occ) * res
        self.costmap = (self.dist_m < INFLATION_RADIUS) | occ

        self.get_logger().info(
            f'Costmap (Euclidean): hard_inflate={INFLATION_RADIUS:.2f} m, '
            f'soft_clearance={PREFERRED_CLEARANCE:.2f} m. Occupied: {int(self.costmap.sum())}')

    def odomcb(self, data):
        pos = data.pose.pose.position
        ori = data.pose.pose.orientation
        yaw = math.atan2(
            2.0 * (ori.w * ori.z + ori.x * ori.y),
            1.0 - 2.0 * (ori.y * ori.y + ori.z * ori.z))
        lin = math.hypot(data.twist.twist.linear.x, data.twist.twist.linear.y)
        ang = abs(data.twist.twist.angular.z)

        self.odom_history.append((pos.x, pos.y, yaw, lin, ang))
        if len(self.odom_history) > 5:
            self.odom_history.pop(0)

        # Smooth pose and velocity over recent samples to suppress Task 3B odom noise
        xs   = [s[0] for s in self.odom_history]
        ys   = [s[1] for s in self.odom_history]
        sins = [math.sin(s[2]) for s in self.odom_history]
        coss = [math.cos(s[2]) for s in self.odom_history]
        lins = [s[3] for s in self.odom_history]
        angs = [s[4] for s in self.odom_history]

        fx = float(np.median(xs))
        fy = float(np.median(ys))
        fyaw = math.atan2(float(np.mean(sins)), float(np.mean(coss)))
        flin = float(np.median(lins))
        fang = float(np.median(angs))

        self.odom = (fx, fy, fyaw, flin, fang)

        now = self.get_clock().now().nanoseconds * 1e-9
        if self.node_start_time is None:
            self.node_start_time = now

        if flin < STILL_SPEED and fang < STILL_SPEED:
            if self.still_since is None:
                self.still_since = now
        else:
            self.still_since = None

    def _world_to_grid(self, x, y):
        info = self.map_info
        col = int((x - info.origin.position.x) / info.resolution)
        row = int((y - info.origin.position.y) / info.resolution)
        return col, row

    def _grid_to_world(self, col, row):
        info = self.map_info
        x = info.origin.position.x + (col + 0.5) * info.resolution
        y = info.origin.position.y + (row + 0.5) * info.resolution
        return x, y

    def _is_occupied(self, r, c):
        return bool(self.costmap[r, c])

    def plan_path(self, start, end):
        if self.costmap is None or self.dist_m is None or self.map_info is None:
            return None

        info = self.map_info
        G_W, G_H = info.width, info.height

        sc, sr = self._world_to_grid(start[0], start[1])
        ec, er = self._world_to_grid(end[0],   end[1])
        sc = max(0, min(G_W-1, sc)); sr = max(0, min(G_H-1, sr))
        ec = max(0, min(G_W-1, ec)); er = max(0, min(G_H-1, er))

        def nearest_free(c, r, label):
            if not self._is_occupied(r, c):
                return c, r
            best = None
            best_d = float('inf')
            for radius in range(1, 25):
                for dc in range(-radius, radius+1):
                    for dr in range(-radius, radius+1):
                        nc, nr = c+dc, r+dr
                        if 0 <= nr < G_H and 0 <= nc < G_W and not self._is_occupied(nr, nc):
                            d = math.hypot(dc, dr)
                            if d < best_d:
                                best_d = d
                                best = (nc, nr)
                if best is not None:
                    self.get_logger().warn(f'{label} occupied -> ({best[0]},{best[1]})')
                    return best
            return c, r

        sc, sr = nearest_free(sc, sr, 'Start')
        ec, er = nearest_free(ec, er, 'End')

        SQ2 = math.sqrt(2)
        def heuristic(c, r):
            dx, dy = abs(ec-c), abs(er-r)
            return (dx+dy) + (SQ2-2)*min(dx,dy)

        heap = [(heuristic(sc,sr), 0.0, sc, sr)]
        came = {}
        gscore = {(sc,sr): 0.0}
        found = False

        span = max(0.05, PREFERRED_CLEARANCE - INFLATION_RADIUS)

        while heap:
            f, g, c, r = heapq.heappop(heap)
            if (c,r) == (ec,er):
                found = True
                break
            if g > gscore.get((c,r), float('inf')) + 1e-9:
                continue
            for dc, dr, cost in (
                (-1,0,1.0),(1,0,1.0),(0,-1,1.0),(0,1,1.0),
                (-1,-1,SQ2),(-1,1,SQ2),(1,-1,SQ2),(1,1,SQ2),
            ):
                nc, nr = c+dc, r+dr
                if not (0 <= nr < G_H and 0 <= nc < G_W):
                    continue
                if self._is_occupied(nr, nc):
                    continue
                # No diagonal corner-cutting
                if dc != 0 and dr != 0:
                    if self._is_occupied(r, nc) or self._is_occupied(nr, c):
                        continue

                # Medial-axis clearance penalty: prefer high-clearance cells
                cell_dist = float(self.dist_m[nr, nc])
                if cell_dist < PREFERRED_CLEARANCE:
                    norm = (PREFERRED_CLEARANCE - cell_dist) / span
                    step_cost = cost * (1.0 + CLEARANCE_WEIGHT * (norm * norm))
                else:
                    step_cost = cost

                ng = g + step_cost
                if ng < gscore.get((nc,nr), float('inf')):
                    gscore[(nc,nr)] = ng
                    came[(nc,nr)] = (c,r)
                    heapq.heappush(heap, (ng + heuristic(nc,nr), ng, nc, nr))

        if not found:
            self.get_logger().error(f'A* no path ({sc},{sr})->({ec},{er})')
            return None

        cell_path = []
        cur = (ec, er)
        while cur in came:
            cell_path.append(cur)
            cur = came[cur]
        cell_path.append((sc, sr))
        cell_path.reverse()

        self.get_logger().info(f'A* raw: {len(cell_path)} cells')

        # Clearance-preserving line-of-sight string-pulling
        def los_clear(c0, r0, c1, r1):
            n = int(max(abs(c1-c0), abs(r1-r0))) + 1
            cs = np.rint(np.linspace(c0, c1, n)).astype(np.int64)
            rs = np.rint(np.linspace(r0, r1, n)).astype(np.int64)
            if bool(self.costmap[rs, cs].any()):
                return False
            min_end = min(float(self.dist_m[r0, c0]), float(self.dist_m[r1, c1]), LOS_SAFE_CLEARANCE)
            req_clearance = max(INFLATION_RADIUS + 0.01, min_end - 0.02)
            return bool(np.all(self.dist_m[rs, cs] >= req_clearance))

        thinned = [cell_path[0]]
        anchor = 0
        last = len(cell_path) - 1
        while anchor < last:
            jumped = False
            for j in range(last, anchor, -1):
                if los_clear(cell_path[anchor][0], cell_path[anchor][1],
                              cell_path[j][0],     cell_path[j][1]):
                    thinned.append(cell_path[j])
                    anchor = j
                    jumped = True
                    break
            if not jumped:
                anchor += 1
                thinned.append(cell_path[anchor])

        n = len(thinned)
        raw_points = []
        for i, (c, r) in enumerate(thinned):
            if i == 0:
                raw_points.append((start[0], start[1]))
            elif i == n-1:
                raw_points.append((end[0], end[1]))
            else:
                raw_points.append(self._grid_to_world(c, r))

        # Subdivide long segments so the robot tracks the planned corridor centerline closely
        points = [raw_points[0]]
        for i in range(1, len(raw_points)):
            x0, y0 = points[-1]
            x1, y1 = raw_points[i]
            seg_len = math.hypot(x1 - x0, y1 - y0)
            if seg_len > MAX_SEGMENT_LEN:
                num_sub = int(math.ceil(seg_len / MAX_SEGMENT_LEN))
                for k in range(1, num_sub + 1):
                    alpha = k / float(num_sub)
                    points.append((x0 + alpha * (x1 - x0), y0 + alpha * (y1 - y0)))
            else:
                points.append((x1, y1))

        self.get_logger().info(
            f'Path: {len(cell_path)} cells -> {len(points)} waypoints '
            f'({start[0]:.2f},{start[1]:.2f})->({end[0]:.2f},{end[1]:.2f})')
        return points

    def publish_path(self, points, start, end):
        path = Path()
        path.header.frame_id = map_frame
        path.header.stamp    = self.get_clock().now().to_msg()

        n = len(points)
        for i, (x, y) in enumerate(points):
            pose = PoseStamped()
            pose.header.frame_id = map_frame
            pose.header.stamp    = path.header.stamp
            pose.pose.position.x = float(x)
            pose.pose.position.y = float(y)
            pose.pose.position.z = 0.0

            if i == 0:
                yaw = start[2]
            elif i == n-1:
                yaw = end[2]
            else:
                nx, ny = points[i+1]
                yaw = math.atan2(ny-y, nx-x)

            qz, qw = yaw_to_quat(yaw)
            pose.pose.orientation.z = qz
            pose.pose.orientation.w = qw
            pose.pose.orientation.x = 0.0
            pose.pose.orientation.y = 0.0
            path.poses.append(pose)

        self.path_pub.publish(path)
        self.get_logger().info(
            f'Path published: {len(points)} poses (step {self.step+1}/{len(steps)})')

    def request_ore_package(self):
        if not self.spawn_client.service_is_ready():
            self.get_logger().warn('/spawn_ore_package not ready')
            return
        self.ore_requested = True
        future = self.spawn_client.call_async(Trigger.Request())

        def _done(fut):
            resp = fut.result()
            if resp is not None:
                self.get_logger().info(
                    f'Ore package: success={resp.success} msg="{resp.message}"')
                if resp.success:
                    self.ore_done = True
                else:
                    self.ore_requested = False
            else:
                self.get_logger().error('Ore package: no response')
                self.ore_requested = False

        future.add_done_callback(_done)

    def _is_standing_still(self):
        if self.odom is None:
            return False
        now = self.get_clock().now().nanoseconds * 1e-9
        # Grace path: if the robot hasn't moved at all since startup
        if self.still_since is None:
            _, _, _, lin, ang = self.odom
            if lin < STILL_SPEED and ang < STILL_SPEED and self.node_start_time is not None:
                return (now - self.node_start_time) > 1.0
            return False
        return (now - self.still_since) >= STILL_DURATION

    def _dist_to(self, tx, ty):
        if self.odom is None:
            return float('inf')
        x, y, *_ = self.odom
        return math.hypot(tx-x, ty-y)

    def _yaw_error(self, target_yaw):
        if self.odom is None:
            return float('inf')
        _, _, yaw, *_ = self.odom
        return abs(wrap_angle(target_yaw - yaw))

    def _arrived_at(self, pose):
        tx, ty, tyaw = pose
        dist = self._dist_to(tx, ty)
        derr = self._yaw_error(tyaw)
        return (dist < ARRIVAL_DIST_M and
                derr < ARRIVAL_YAW_RAD and
                self._is_standing_still())

    def process_planning(self):
        try:
            if self.grid is None or self.costmap is None or self.odom is None:
                return
            if self.step >= len(steps):
                return

            start_pose, end_pose = steps[self.step]

            if not self.path_published:
                if not self._is_standing_still():
                    return
                points = self.plan_path(start_pose, end_pose)
                if points is None:
                    self.get_logger().error(f'Step {self.step+1}: planning failed, retrying...')
                    return
                self.publish_path(points, start_pose, end_pose)
                self.path_published = True
                return

            if self.step == 0:
                if not self._arrived_at(end_pose):
                    return
                if not self.ore_requested:
                    self.get_logger().info('At ore drop. Requesting ore package...')
                    self.request_ore_package()
                    return
                if not self.ore_done:
                    return
                self.get_logger().info('Step 1 complete. Advancing to step 2.')
                self.step += 1
                self.path_published = False
                return

            if not self._arrived_at(end_pose):
                return

            if self.step == 1:
                # stopped beside the arm with the package aboard: tell the arm, then stay put
                # until the package has really left the deck.
                if self.wait_start is None:
                    self.wait_start = self.get_clock().now().nanoseconds * 1e-9
                    self.get_logger().info('Stopped at the arm. Signalling the arm to take the package.')
                self.ready_pub.publish(Bool(data=True))
                if not (self.package_picked or self.arm_gave_up):
                    return
                # let the lifted package clear the deck before driving off
                now = self.get_clock().now().nanoseconds * 1e-9
                if not hasattr(self, 'picked_time'):
                    self.picked_time = now
                if now - self.picked_time < 0.4:
                    return

            self.get_logger().info(f'Step {self.step+1} complete. Advancing.')
            self.step += 1
            self.path_published = False
            if self.step >= len(steps):
                self.get_logger().info('All steps complete. Mission finished.')

        except Exception as e:
            self.get_logger().error(f'process_planning: {e}')


def main(args=None):
    if args is None:
        args = sys.argv
    if '--ros-args' not in args:
        args = list(args) + ['--ros-args', '-p', 'use_sim_time:=true']
    rclpy.init(args=args)
    ebot_planner_class = ebot_planner()
    try:
        rclpy.spin(ebot_planner_class)
    except KeyboardInterrupt:
        pass
    finally:
        ebot_planner_class.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()

