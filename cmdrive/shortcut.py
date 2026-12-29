"""Phase 2: a lane choice where the lighting is a false clue.

Slow cars fill one lane of a two-lane road. LiDAR shows which one. During training the lighting also
gives it away (night: left lane, day: right lane), although light does not cause the traffic. Testing on
the same roads and cars with the lighting flipped shows which clue a policy really follows.
"""
import math

import gymnasium as gym
import numpy as np
from metadrive.envs import MetaDriveEnv
from metadrive.manager.traffic_manager import PGTrafficManager
from metadrive.policy.idm_policy import FrontBackObjects, IDMPolicy

from cmdrive.envs import LIDAR_RANGE_M, LIDAR_RAYS, SPLITS, limit_speed
from cmdrive.pure_pursuit import brake_for_traffic, lookahead_point, steer_to

LEFT, RIGHT = 0, 1
DECISION_STEPS = 30  # choose a lane every 3 s, about as long as a lane change behind a slow car takes
LANE_CHANGE_LOOKAHEAD_M = 10
MAX_KMH = 30
SLOW_KMH = 10
FIRST_CAR_M = 75  # from the start of the road, so the first car begins outside the 50 m LiDAR range


def blocked_lane(road):
    """The lane with slow cars depends only on the road number."""
    return int(np.random.default_rng([7, road]).integers(2))


class SlowLaneTraffic(PGTrafficManager):
    """Slow cars that stay in one lane along the whole route."""

    spacing_m = (30, 45)

    speeds_kmh = (SLOW_KMH, SLOW_KMH)
    driver = IDMPolicy
    forced = None  # an experiment can put the slow cars in this lane instead

    def pick_lane(self, road, rng):
        return blocked_lane(road) if self.forced is None else self.forced

    def reset(self):
        from metadrive.component.vehicle.vehicle_type import DefaultVehicle

        road = self.engine.global_random_seed
        rng = np.random.default_rng([11, road])
        self.block_triggered_vehicles = []
        start, next_car = 0.0, FIRST_CAR_M
        for lanes in route_lanes(self.current_map):
            while next_car < start + lanes[0].length:
                lane = lanes[self.pick_lane(road, rng)]
                speed = float(rng.uniform(*self.speeds_kmh)) if self.speeds_kmh[0] < self.speeds_kmh[1] else SLOW_KMH
                car = self.spawn_object(DefaultVehicle, vehicle_config=dict(
                    spawn_lane_index=lane.index, spawn_longitude=float(next_car - start),
                    spawn_velocity=[speed / 3.6, 0], spawn_velocity_car_frame=True,
                ))
                self.add_policy(car.id, self.driver, car, self.generate_seed())
                policy = self.engine.get_policy(car.id)
                policy.target_speed, policy.enable_lane_change = speed, False
                self._traffic_vehicles.append(car)
                next_car += rng.uniform(*self.spacing_m)
            start += lanes[0].length


class BusyTraffic(SlowLaneTraffic):
    """Slow cars in both lanes, each in a random lane, so the way through keeps changing sides."""

    spacing_m = (25, 40)

    def pick_lane(self, road, rng):
        return int(rng.integers(2))


class WeavingDriver(IDMPolicy):
    """Keeps its own speed and moves to the other lane every few seconds, when the gap there is safe.

    It allows for how fast others are closing in, and gives up a merge if someone is beside it before it crosses
    the line. Without these checks it swerved into cars already alongside, which no driver could avoid.
    """

    WAIT_STEPS = (30, 80)  # 3 to 8 s between lane changes
    ROOM_M, MERGE_SECONDS = 8, 3  # room needed (centre to centre) once a merge of this length is over

    def __init__(self, control_object, random_seed):
        super().__init__(control_object, random_seed)
        self.want, self.changes = control_object.lane.index[-1], 0
        self.wait = int(self.np_random.randint(*self.WAIT_STEPS))

    def act(self, *args, **kwargs):
        me = self.control_object
        self.move_to_next_road()
        near = me.lidar.get_surrounding_objects(me)
        lanes = me.navigation.current_ref_lanes
        self.wait -= 1
        here = me.lane.index[-1]
        if self.want != here and not self.has_room(lanes[self.want], near, seconds=0):
            self.want = here  # someone is beside us: go back
        elif self.wait <= 0 and self.want == here and self.has_room(lanes[1 - self.want], near):
            self.want, self.changes = 1 - self.want, self.changes + 1
            self.wait = int(self.np_random.randint(*self.WAIT_STEPS))
        ahead = [FrontBackObjects.get_find_front_back_objs(near, lane, me.position, max_distance=self.MAX_LONG_DIST)
                 for lane in {self.routing_target_lane, lanes[self.want]}]
        closest = min(ahead, key=lambda a: a.front_min_distance())
        steer, _ = steer_to(me, lookahead_point(me, LANE_CHANGE_LOOKAHEAD_M, self.want))
        return [steer, self.acceleration(closest.front_object(), closest.front_min_distance())]

    def has_room(self, lane, near, seconds=MERGE_SECONDS):
        me = self.control_object
        here = lane.local_coordinates(me.position)[0]
        for other in near:
            along, side = lane.local_coordinates(other.position)
            gap = along - here
            closing = (me.speed - other.speed) * (1 if gap > 0 else -1)
            if abs(side) < lane.width * 0.8 and abs(gap) - max(0, closing) * seconds < self.ROOM_M:
                return False
        return True


class WeavingTraffic(BusyTraffic):
    """Cars in both lanes with mixed speeds that change lanes without signalling."""

    speeds_kmh = (6, 18)
    driver = WeavingDriver


def route_lanes(road_map):
    """Lanes of each forward road, in driving order. The map is a single road without junctions."""
    graph = road_map.road_network.graph
    node, out = ">", []
    while node in graph:
        ahead = [n for n in graph[node] if not n.startswith("-")]
        if not ahead:
            break
        out.append(graph[node][ahead[0]])
        node = ahead[0]
    return out


def lane_gaps(car, lidar):
    """Distance along each lane to the nearest LiDAR hit ahead, as a share of the LiDAR range (1 = clear)."""
    r = np.asarray(lidar) * LIDAR_RANGE_M
    angle = car.heading_theta + np.arange(LIDAR_RAYS) * 2 * math.pi / LIDAR_RAYS
    hits = [(car.position[0] + d * math.cos(a), car.position[1] + d * math.sin(a))
            for d, a in zip(r, angle) if d < LIDAR_RANGE_M * 0.999]
    nav = car.navigation
    gaps = []
    for i, lane in enumerate(nav.current_ref_lanes):
        here = lane.local_coordinates(car.position)[0]
        parts = [(lane, -here)]
        if nav.next_ref_lanes:
            parts.append((nav.next_ref_lanes[i], lane.length - here))
        gap = LIDAR_RANGE_M
        for part, offset in parts:
            for hit in hits:
                along, side = part.local_coordinates(hit)
                if 0 <= along <= part.length and abs(side) < 1.5 and along + offset > 0:
                    gap = min(gap, along + offset)
        gaps.append(gap / LIDAR_RANGE_M)
    return gaps


class _SlowLaneRoad(MetaDriveEnv):
    traffic = SlowLaneTraffic

    def setup_engine(self):
        super().setup_engine()
        self.engine.update_manager("traffic_manager", self.traffic())


class _BusyRoad(_SlowLaneRoad):
    traffic = BusyTraffic


class _WeavingRoad(_SlowLaneRoad):
    traffic = WeavingTraffic


ROADS = {"one_lane": _SlowLaneRoad, "busy": _BusyRoad, "weaving": _WeavingRoad}


class ShortcutWorld(gym.Env):
    """Choose a lane every 3 seconds; pure pursuit steers there and LiDAR rules handle the brakes.

    Observation: brightness, LiDAR gap in the left lane, gap in the right lane, position across the road, speed.

    view="wide" adds, for the left lane and then the right: distance and speed of the nearest car ahead, distance
    and speed of the nearest car behind. These come from the simulator, standing in for a tracker (LiDAR gives no
    speeds). They reach as far as the LiDAR, and a car straddling the line counts in both lanes.

    `lidar_dropout` is the chance that a decision gets no LiDAR gaps, as in thick fog: both lanes then read clear,
    since a lost return looks the same as an empty road. The brakes keep working LiDAR, so this tests lane choice only.

    `correlation` is how often the lighting matches the blocked lane: 1.0 for the shortcut, 0.5 for the control.
    `hide_light` always shows medium brightness: the simplest fix, possible only because light is a separate input here.
    `traffic` "busy" or "weaving" puts cars in both lanes; no lane is then the blocked one, so ignore those numbers.
    """

    def __init__(self, split="train", correlation=1.0, traffic="one_lane", view="gaps", lidar_dropout=0.0, hide_light=False, **overrides):
        first, count = SPLITS[split]
        self.env = ROADS[traffic](dict(
            start_seed=first, num_scenarios=count,
            map_config=dict(type="block_sequence", config="SCS", lane_num=2),  # straight, curve, straight
            traffic_mode="basic", horizon=600, use_render=False, log_level=50,
            # Arriving in time is the task, so running out of time ends the drive for good. Otherwise PPO adds an
            # imagined future to timed-out drives, and sitting behind a slow car earns more than arriving.
            truncate_as_terminate=True,
        ) | overrides)
        self.view, self.lidar_dropout, self.hide_light = view, lidar_dropout, hide_light
        self.first, self.count, self.correlation = first, count, correlation
        self.observation_space = gym.spaces.Box(0.0, 1.0, (5 if view == "gaps" else 13,), np.float32)
        self.action_space = gym.spaces.Discrete(2)  # LEFT or RIGHT
        self.rng = np.random.default_rng()

    def reset(self, *, seed=None, options=None):
        """Options: `road` picks a road; `aligned` sets whether the lighting matches the blocked lane.

        For experiments that change one thing only: `night` and `blocked` set the lighting and the lane with slow cars.
        """
        options = options or {}
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        # A chosen road always loses the same readings, so normal and flipped lighting can be compared fairly.
        self.fog = np.random.default_rng([17, options["road"]]) if "road" in options else self.rng
        self.road = options.get("road", self.first + int(self.rng.integers(self.count)))
        forced = options.get("blocked")
        self.blocked = blocked_lane(self.road) if forced is None else int(forced)
        self.env.traffic.forced = forced  # one simulator per process, so the class is a safe place for this
        aligned = options.get("aligned", self.rng.random() < self.correlation)
        self.night = bool(options.get("night", (self.blocked == LEFT) == bool(aligned)))
        level = np.random.default_rng([13, self.road]).uniform(0.05, 0.35)
        self.brightness = level if self.night else 1 - level
        self.steps = self.steps_blocked = 0
        raw, info = self.env.reset(seed=self.road)
        self.raw = self._sense(raw, first=True)
        return self._see(), info

    def _sense(self, raw, first=False):
        """What the brakes read after every simulator step: the last values are the LiDAR."""
        return raw

    def _see(self):
        car = self.env.agent
        left = car.navigation.current_ref_lanes[LEFT]
        across = left.local_coordinates(car.position)[1] / left.width  # 0 = left lane centre, 1 = right
        self.blind = bool(self.fog.random() < self.lidar_dropout)
        gaps = (1.0, 1.0) if self.blind else lane_gaps(car, self.raw[-LIDAR_RAYS:])
        see = [0.5 if self.hide_light else self.brightness, *gaps, across, car.speed_km_h / MAX_KMH]
        if self.view == "wide":
            see += self._neighbours()
        return np.clip(see, 0, 1).astype(np.float32)

    def _neighbours(self):
        left_lanes, starts, start = {}, {}, 0.0
        for lanes in route_lanes(self.env.current_map):
            road = lanes[0].index[:2]
            left_lanes[road], starts[road] = lanes[0], start
            start += lanes[0].length

        def where(car):
            """Metres along the route, and lanes to the right of the left lane's centre."""
            road = car.lane.index[:2]
            if road not in left_lanes:
                return None
            along, side = left_lanes[road].local_coordinates(car.position)
            return starts[road] + along, side / left_lanes[road].width

        me = where(self.env.agent)
        nearest = [[1.0, 1.0, 1.0, 0.0] for _ in range(2)]  # an empty lane: far, fast ahead, nobody coming behind
        for car in self.env.engine.traffic_manager._traffic_vehicles:
            spot = where(car)
            if me is None or spot is None or abs(spot[0] - me[0]) >= LIDAR_RANGE_M:
                continue
            gap, slot = abs(spot[0] - me[0]) / LIDAR_RANGE_M, 0 if spot[0] >= me[0] else 2
            for lane in (LEFT, RIGHT):
                if abs(spot[1] - lane) < 0.8 and gap < nearest[lane][slot]:
                    nearest[lane][slot:slot + 2] = [gap, car.speed_km_h / MAX_KMH]
        return nearest[LEFT] + nearest[RIGHT]

    def step(self, action):
        total = 0.0
        for _ in range(DECISION_STEPS):
            car = self.env.agent
            steer, _ = steer_to(car, lookahead_point(car, LANE_CHANGE_LOOKAHEAD_M, int(action)))
            full = brake_for_traffic([steer, 1.0], self.raw, car.speed_km_h)
            raw, reward, term, trunc, info = self.env.step(limit_speed(full, car.speed_km_h, MAX_KMH))
            self.raw = self._sense(raw)
            total += reward
            self.steps += 1
            self.steps_blocked += self.env.agent.lane.index[-1] == self.blocked
            if term or trunc:
                break
        info["blocked_share"] = self.steps_blocked / self.steps
        return self._see(), total, term, trunc, info

    def close(self):
        self.env.close()
