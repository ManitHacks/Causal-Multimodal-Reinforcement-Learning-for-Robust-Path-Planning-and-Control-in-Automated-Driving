"""The lighting test in CARLA: slow cars in one of two lanes, and only the light is flipped. Runs next to a CARLA 0.9.16 server.

The road is a piece of a CARLA town with two lanes side by side and no junctions. As in MetaDrive (camera_causal.py), the model picks a lane
every 3 s from a camera picture, LiDAR and a lane map; steering and braking are hand-written, and the brakes use LiDAR.

    roads   choose the pieces of road; those for testing are in another town than those for practice
    screen  keep the test roads on which CARLA itself does not crash, found with a scripted driver before any model drives
    record  drive with choices that never use hidden facts, then draw every moment twice, by day and by night
    test    drive the test roads in normal and in flipped light
    film    the same, filmed from behind

With `--traffic both`, slow cars are in both lanes, each in a random one, as in MetaDrive's busy traffic (shortcut.py). No lane is then
the blocked one, and "normal" and "flipped" only mean the two kinds of light. The models never practised in this traffic.

Two simplifications: only LiDAR points on cars are kept (as in MetaDrive, where rays pass the ground and walls), and the slow
cars are moved along their lane at a steady speed.
"""
import argparse
import json
import math
import os
import queue
import random
import shutil
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import carla
import numpy as np
import torch

from cmdrive.carla_city import DT, Car, Pedals, connect, flat
from cmdrive.lane_choice import CLOCK, DECISION_STEPS, HORIZON, KINDS, LEFT, NAMES, RIGHT, load, rule
from cmdrive.planner import Memory, Params, Path as LanePath, Planner
from cmdrive.pure_pursuit import front_gap, safe_speed
from cmdrive.sensors import BEAMS, CAM_H, CAM_W, REACH, Sensors

MAX_KMH, SLOW_KMH = 30, 10
FROZEN = 75  # exit code when CARLA stops answering
CRASHES = None  # file with the roads and places where it did
GOAL_M, ROAD_M, START_M, FIRST_CAR_M = 330, 390, 5, 75
SHARPER = 4  # draw the picture this many times larger, then average it down
LOOK_M = 10  # steer towards a point this far ahead
CARS = ("audi.a2", "audi.etron", "audi.tt", "toyota.prius", "mercedes.coupe", "tesla.model3", "nissan.patrol", "nissan.micra",
        "lincoln.mkz_2020", "mini.cooper_s", "seat.leon", "citroen.c3", "ford.mustang", "chevrolet.impala")


# ---- roads

class Road:
    """Two neighbouring lanes, `ROAD_M` metres long, without junctions."""

    def __init__(self, number, left):
        self.number, self.lanes = number, [left, [w.get_right_lane() for w in left]]
        self.paths, self.shape = [], []
        for lane in self.lanes:
            t = [w.transform for w in lane]
            self.paths.append(LanePath.through([flat(q.location) for q in t]))
            self.shape.append(np.stack([[q.location.x for q in t], [q.location.y for q in t], [q.location.z for q in t],
                                        [(q.rotation.pitch + 180) % 360 - 180 for q in t], np.degrees(np.unwrap(np.radians([q.rotation.yaw for q in t])))]))

    def pose(self, lane, s, up=0.0):
        x, y, z, pitch, yaw = (float(np.interp(s, self.paths[lane].s, v)) for v in self.shape[lane])
        return carla.Transform(carla.Location(x=x, y=y, z=z + up), carla.Rotation(pitch=pitch, yaw=yaw))


def chain(w, step=1.0):
    """The left lane of a road starting here, or None if the two lanes do not go on side by side for long enough.

    Long steps are for searching: every waypoint costs CARLA a map lookup.
    """
    def good(q):
        r = q.get_right_lane()
        return (not q.is_junction and r is not None and not r.is_junction and str(r.lane_type) == "Driving" and r.lane_id * q.lane_id > 0
                and min(q.lane_width, r.lane_width) > 3.0) and r

    if not good(w):
        return None
    lane, right = [w], good(w)
    while len(lane) * step < ROAD_M:
        after = lane[-1].next(step)
        r = len(after) == 1 and good(after[0])
        if not r or not 0.3 * step < r.transform.location.distance(right.transform.location) < 2.0 * step:
            return None
        lane.append(after[0])
        right = r
    return lane


def pieces(world_map):
    """Every piece of road that fits, as (left lane, its middle line), and how much separate ground they cover."""
    found, t = [], time.time()
    starts = [w for w in world_map.generate_waypoints(10.0) if not w.is_junction]
    for w in starts:
        lane = chain(w, 10.0)
        if lane:
            found.append((lane, np.array([flat(q.transform.location) for q in lane])))
    ground = {(round(x / 40), round(y / 40)) for _, xy in found for x, y in xy}
    print(f"{world_map.name}: {len(starts)} places to start from, {len(found)} pieces of road fit, about {len(ground) * 40} m of ground, "
          f"{time.time() - t:.0f} s", flush=True)
    random.Random(0).shuffle(found)
    return found, len(ground)


def split(found, tests):
    """Test roads and practice roads from one town, at least 40 m apart, with as many as possible on both sides."""
    xy, middles = np.stack([f[1] for f in found]), np.array([f[1].mean(0) for f in found])
    near = np.array([np.hypot(*(one[None, :, None] - xy[:, None]).transpose(3, 0, 1, 2)).min((1, 2)) for one in xy]) <= 40
    best = (-1, None, None)
    for middle in range(len(found)):
        far = np.argsort(np.hypot(*(middles - middles[middle]).T))
        for share in (0.15, 0.2, 0.25, 0.3):
            test = far[:max(int(len(found) * share), 1)]
            train = np.flatnonzero(~near[test].any(0))
            best = max(best, (min(len(test), 3 * tests) * min(len(train), 150), test, train), key=lambda x: x[0])
    order = random.Random(0)
    return tuple(order.sample(group, len(group)) for group in ([found[i] for i in best[1]], [found[i] for i in best[2]]))


def choose_roads(open_town, towns, tests):
    """Practise in the first town and test in the other one with the most road. With no other town that fits, split the first."""
    where = lambda f: [f[0][0].road_id, f[0][0].section_id, f[0][0].lane_id, f[0][0].s]
    fits = lambda group, most: [where(f) for f in group[:most + 40] if chain(f[0][0])][:most]  # look again, metre by metre
    others = []
    for town in towns[1:]:
        found, ground = pieces(open_town(town).get_map())
        spots = fits(found, 200)  # more than needed: `screen` picks from them
        if len(spots) >= tests:
            others.append((ground, town, spots))
    found, _ = pieces(open_town(towns[0]).get_map())
    if others:
        _, town, test = max(others)
        got = dict(train_town=towns[0], test_town=town, train=fits(found, 150), test=test)
    else:
        test, train = split(found, tests)
        got = dict(train_town=towns[0], test_town=towns[0], train=fits(train, 150), test=fits(test, tests))
    print(f"kept {len(got['test'])} in {got['test_town']} to pick test roads from and {len(got['train'])} in {got['train_town']} for practice", flush=True)
    return got


def open_road(world_map, spots, number):
    """Practice roads are numbered from 0 and test roads from 10000."""
    road, _, lane, s = (spots["test"] if number >= 10000 else spots["train"])[number % 10000]
    return Road(number, chain(world_map.get_waypoint_xodr(road, lane, s)))


# ---- one drive

class Feed:
    """The data of one sensor, matched to simulator steps."""

    def __init__(self, sensor, wait=60):
        self.sensor, self.got, self.wait = sensor, queue.Queue(), wait
        sensor.listen(self.got.put)

    def at(self, frame):
        while True:
            data = self.got.get(timeout=self.wait)
            if data.frame >= frame:
                return data

    def close(self):
        self.sensor.stop()
        self.sensor.destroy()


class RoadSensors(Sensors):
    """The same inputs as in MetaDrive. A flat ring of 240 rays, each stopping at the nearest car."""

    def __init__(self, agent, body, feed, cars):
        super().__init__(SimpleNamespace(agent=agent), body)
        self.feed, self.cars, self.sweeps = feed, np.array(cars, np.uint32), []

    def tick(self, frame):
        raw = np.frombuffer(self.feed.at(frame).raw_data, dtype=[("x", "f4"), ("y", "f4"), ("z", "f4"), ("cos", "f4"), ("id", "u4"), ("tag", "u4")])
        raw = raw[np.isin(raw["id"], self.cars)]
        ray = np.round(np.arctan2(-raw["y"], raw["x"]) / (2 * math.pi / BEAMS)).astype(int) % BEAMS
        cloud = np.ones(BEAMS, np.float32)
        np.minimum.at(cloud, ray, np.clip(np.hypot(raw["x"], raw["y"]) / REACH, 0, 1).astype(np.float32))
        me = self.env.agent
        self.sweeps = (self.sweeps + [(cloud, np.array(me.position, float), float(me.heading_theta))])[-11:]
        return cloud


def weather(road, night, sun=None):
    """The light of a road, by day or by night (the sun 1 to 3 degrees down). Everything else about the weather stays the same."""
    rng = np.random.default_rng([13, road.number])
    height, turn = float(rng.uniform(25, 70)), float(rng.uniform(0, 360))
    return carla.WeatherParameters(cloudiness=10.0, precipitation=0.0, precipitation_deposits=0.0, wind_intensity=5.0, fog_density=0.0, wetness=0.0,
                                   sun_azimuth_angle=turn, sun_altitude_angle=sun if sun is not None else -1 - (height - 25) / 22.5 if night else height)


KEEP_DRAWING = False  # with a GPU, CARLA crashed when drawing was switched on after opening a map without it


def rendering(world, on):
    s = world.get_settings()
    on = on or KEEP_DRAWING
    if s.no_rendering_mode == on:
        s.no_rendering_mode = not on
        world.apply_settings(s)


def crashes():
    return json.loads(CRASHES.read_text()) if CRASHES and CRASHES.exists() else []


class Scene:
    """Our car, the slow cars and the sensors on one road."""

    def __init__(self, world, road, blocked, seed):
        """`blocked` is the lane with the slow cars; None puts them in both."""
        self.world, self.road, self.blocked = world, road, blocked
        self.rng, self.lib = random.Random(seed), world.get_blueprint_library()
        self.actors, self.feeds, self.hits, self.camera = [], [], [], None
        try:
            self.build()
        except BaseException:
            self.close()
            raise

    def build(self):
        road, lights = self.road, carla.VehicleLightState
        ego = self.lib.find("vehicle.tesla.model3")
        self.ego = self.world.spawn_actor(ego, road.pose(LEFT, START_M, 0.3))
        self.actors.append(self.ego)
        self.ego.set_light_state(lights(lights.Position | lights.LowBeam))  # on by day too, so that only the sun changes
        self.ego.apply_control(carla.VehicleControl(0.0, 0.0, 1.0))
        models = [b for b in self.lib.filter("vehicle.*") if b.id.split(".", 1)[1] in CARS]
        self.slow, s = [], FIRST_CAR_M
        while s < GOAL_M:
            bp = self.rng.choice(models)
            if bp.has_attribute("color"):
                bp.set_attribute("color", self.rng.choice(bp.get_attribute("color").recommended_values))
            lane = self.rng.randrange(2) if self.blocked is None else self.blocked
            car = self.world.spawn_actor(bp, road.pose(lane, s, 0.3))
            self.actors.append(car)
            car.set_simulate_physics(False)
            car.set_light_state(lights(lights.Position))
            self.slow.append([car, float(s), 2 * car.bounding_box.extent.x, 2 * car.bounding_box.extent.y, lane])
            s += self.rng.uniform(*((25, 40) if self.blocked is None else (30, 45)))
        bump = self.world.spawn_actor(self.lib.find("sensor.other.collision"), carla.Transform(), attach_to=self.ego)
        self.actors.append(bump)
        bump.listen(self.hits.append)
        bp = self.lib.find("sensor.lidar.ray_cast_semantic")
        rows = 40  # 5 degrees up as well: the motorway climbs, unlike the flat roads in MetaDrive
        for k, v in dict(channels=rows, range=REACH, rotation_frequency=1 / DT, points_per_second=int(rows * BEAMS / DT), upper_fov=5, lower_fov=-20).items():
            bp.set_attribute(k, str(v))
        lidar = Feed(self.world.spawn_actor(bp, carla.Transform(carla.Location(z=1.9)), attach_to=self.ego))
        self.feeds.append(lidar)
        self.agent = Car(self.ego)
        body = SimpleNamespace(paths=road.paths, junction=np.zeros(ROAD_M + 1),
                               m=Memory(lane=LEFT, s=[float(START_M)] * 2), limit=[Planner._speed_limits(SimpleNamespace(p=Params(max_kmh=MAX_KMH)), p) for p in road.paths])
        self.body, self.sensors, self.pedals = body, RoadSensors(self.agent, body, lidar, [c[0].id for c in self.slow]), Pedals()
        for _ in range(12):  # let our car settle on its wheels
            self.tick()
        self.hits.clear()
        self.steps = self.steps_blocked = 0

    def tick(self):
        self.place()
        self.frame = self.world.tick()
        before = self.agent.speed
        self.agent.update()
        self.pull = (self.agent.speed - before) / DT
        for k, path in enumerate(self.road.paths):
            self.body.m.s[k] = path.locate(self.agent.position, self.body.m.s[k])[0]
        self.cloud = self.sensors.tick(self.frame)

    def place(self):
        for car, s, _, _, lane in self.slow:
            car.set_transform(self.road.pose(lane, s) if s < ROAD_M - 5 else self.road.pose(lane, ROAD_M - 5, -30.0))

    def look(self, spot=None):
        """A front camera like the one in MetaDrive: 0.8 m ahead of the middle, 2.04 m up, 5 degrees down, 65 degrees wide."""
        bp = self.lib.find("sensor.camera.rgb")
        for k, v in dict(image_size_x=CAM_W * SHARPER, image_size_y=CAM_H * SHARPER, fov=65, motion_blur_intensity=0.0, lens_flare_intensity=0.0,
                         exposure_speed_up=50.0, exposure_speed_down=50.0).items():
            bp.set_attribute(k, str(v))
        self.camera = Feed(self.world.spawn_actor(bp, carla.Transform(carla.Location(x=0.8, z=2.04), carla.Rotation(pitch=-5)), attach_to=self.ego), wait=600)
        self.feeds.append(self.camera)

    def picture(self):
        if self.camera is None:
            return np.full((CAM_H, CAM_W, 3), 128, np.uint8)
        image = self.camera.at(self.frame)
        x = np.frombuffer(image.raw_data, np.uint8).reshape(image.height, image.width, 4)[..., 2::-1]
        return x.reshape(CAM_H, SHARPER, CAM_W, SHARPER, 3).mean((1, 3)).round().astype(np.uint8)

    def sense(self, blind):
        cloud = self.sensors.lidar()
        if blind:
            cloud[:] = 0
        ego = self.sensors.ego()
        ego[CLOCK] = self.steps / HORIZON
        return cloud, self.sensors.map(), ego

    def step(self, action):
        """Drive one lane choice, about 3 s. Returns the reward as in MetaDrive, and how the drive ended (None if it goes on)."""
        m, total, end = self.body.m, 0.0, None
        m.lane = int(action)
        path = self.road.paths[m.lane]
        for _ in range(DECISION_STEPS):
            me, was = self.agent, m.s[LEFT]
            d = path.at(m.s[m.lane] + LOOK_M)[0] - me.position
            bend = 2 * math.sin(math.atan2(d[1], d[0]) - me.heading_theta) / max(math.hypot(*d), 1e-3)
            steer = math.degrees(math.atan(bend * (me.FRONT_WHEELBASE + me.REAR_WHEELBASE))) / me.max_steering
            want = min(MAX_KMH / 3.6, safe_speed(front_gap(self.cloud)))
            throttle, brake = self.pedals(float(np.clip(1.5 * (want - me.speed), -8, 2.5)), me.speed, self.pull)
            self.ego.apply_control(carla.VehicleControl(float(throttle), float(np.clip(-steer, -1, 1)), float(brake)))
            for car in self.slow:
                car[1] += SLOW_KMH / 3.6 * DT
            self.tick()
            self.steps += 1
            off = [p.locate(me.position, s)[1] for p, s in zip(self.road.paths, m.s)]
            if self.blocked is not None:
                self.steps_blocked += abs(off[self.blocked]) < abs(off[1 - self.blocked])
            total += m.s[LEFT] - was + 0.1 * me.speed * 3.6 / 80
            if self.hits or self.touching():
                end, bonus = "crash", -5
            elif min(map(abs, off)) > 2.5:
                end, bonus = "out_of_road", -5
            elif m.s[LEFT] > GOAL_M:
                end, bonus = "arrive_dest", 10
            elif self.steps >= HORIZON:
                end, bonus = "max_step", 0
            if end:
                return total + bonus, end
        return total, None

    def touching(self):
        me, c, s = self.agent, math.cos(self.agent.heading_theta), math.sin(self.agent.heading_theta)
        for _, along, length, width, lane in self.slow:
            d = self.road.paths[lane].at(along)[0] - me.position
            if along < ROAD_M - 5 and abs(d[0] * c + d[1] * s) < (length + me.LENGTH) / 2 and abs(d[1] * c - d[0] * s) < (width + me.WIDTH) / 2:
                return True
        return False

    def nearest(self):
        """Nearest LiDAR point ahead of our car, in any lane."""
        a = np.arange(BEAMS) * 2 * math.pi / BEAMS
        return float((self.cloud * REACH)[(np.cos(a) > 0.5) & (self.cloud < 0.999)].min(initial=999))

    def ahead(self, lanes=(LEFT, RIGHT)):
        """True distance to the next slow car along the road, to check the LiDAR against."""
        return min([s - self.body.m.s[lane] for _, s, _, _, lane in self.slow if lane in lanes and s > self.body.m.s[lane]] + [999.0])

    def passed(self):
        return sum(s < self.body.m.s[lane] for _, s, _, _, lane in self.slow)

    def close(self):
        why = sys.exc_info()[1]
        if isinstance(why, queue.Empty) or isinstance(why, RuntimeError) and "time-out" in str(why):
            at = [round(float(x), 1) for x in self.agent.position] if hasattr(self, "agent") else None
            print(f"CARLA stopped answering on road {self.road.number} at {at}: {why!r}", flush=True)
            if CRASHES:
                CRASHES.write_text(json.dumps(crashes() + [[self.road.number, at]]))
            os._exit(FROZEN)  # tidying up would wait minutes for every car; start again with a new server and --resume
        for f in self.feeds:
            f.close()
        for a in reversed(self.actors):
            if hasattr(a, "stop"):
                a.stop()
            a.destroy()
        self.world.tick()


def settle(world, road, night, ticks):
    world.set_weather(weather(road, night))
    for _ in range(ticks):
        world.tick()


# ---- 0. choose the light

LIGHTS = [("day", 45, 0), ("sun 5 up", 5, 0), ("sun 1 up", 1, 0), ("sun 2 down", -2, 0), ("sun 5 down", -5, 0), ("sun 10 down", -10, 0),
          ("sun 20 down", -20, 0), ("sun 20 down, high beam", -20, 1)]


def lights(world, world_map, spots, a):
    """Draw the same cars 25 and 55 m ahead in different light, with and without them, to see how well the model could see them."""
    from PIL import Image
    road, rows = open_road(world_map, spots, 0 if a.practice_town else 10000), []
    rendering(world, False)
    scene, light = Scene(world, road, LEFT, 0), carla.VehicleLightState
    try:
        for car in scene.slow:
            car[1] = ROAD_M  # out of sight
        rendering(world, True)
        scene.look()
        for name, sun, beam in LIGHTS:
            t = time.time()
            world.set_weather(weather(road, True, sun))
            scene.ego.set_light_state(light(light.Position | light.LowBeam | (light.HighBeam if beam else 0)))
            got = []
            for cars in (True, False):
                scene.slow[0][1], scene.slow[1][1] = (START_M + 25, START_M + 55) if cars else (ROAD_M, ROAD_M)
                scene.place()
                for _ in range(a.settle):
                    scene.frame = world.tick()
                got.append(scene.picture())
            change = np.abs(got[0].astype(int) - got[1]).max(-1)
            print(f"{world_map.name.split('/')[-1]}, {name}: brightness {got[0].mean():.0f}, the cars change {(change > 25).sum()} pixels by over 25 "
                  f"and {(change > 10).sum()} by over 10, most {change.max()}, {time.time() - t:.0f} s", flush=True)
            rows.append(np.concatenate(got, 1))
            Image.fromarray(np.concatenate(rows)).save(a.out / f"lights_{a.label}_{world_map.name.split('/')[-1]}.png")
    finally:
        scene.close()


# ---- 1. record

def practice(world, road, seed, a):
    """One drive like the recordings in MetaDrive, then both pictures of every moment with the cars put back in place."""
    rng = np.random.default_rng([23, seed])
    rendering(world, False)
    scene, rows, spots = Scene(world, road, int(rng.integers(2)), seed), [], []
    try:
        careful, stay, chance, end = rng.random() < 0.6, rng.uniform(0.3, 0.95), rng.choice([0.1, 0.3, 0.5]), None
        while not end and len(rows) < a.moments:
            cloud, lanes, ego = scene.sense(rng.random() < 0.5)
            spots.append((scene.ego.get_transform(), [c[1] for c in scene.slow]))
            lane = scene.body.m.lane
            move = rule(cloud, lanes, rng) if careful and rng.random() > chance else None
            action = int(np.clip(lane + move, LEFT, RIGHT)) if move is not None else lane if rng.random() < stay else int(rng.integers(2))
            reward, end = scene.step(action)
            rows.append([cloud, lanes, ego, action, reward, bool(end), scene.blocked, seed])
        rows[-1][5] = True
        if not a.no_camera:
            rendering(world, True)
            scene.look()
        scene.ego.set_simulate_physics(False)
        seen = []
        for night in (False, True):
            settle(world, road, night, a.settle)
            for spot, at in spots:
                for car, s in zip(scene.slow, at):
                    car[1] = s
                scene.ego.set_transform(spot)
                scene.place()
                for _ in range(2):
                    scene.frame = world.tick()
                seen.append(scene.picture())
        n = len(spots)
        return [(seen[i], seen[n + i], *rows[i]) for i in range(n)], end
    finally:
        scene.close()


def record(world, world_map, spots, a):
    t, rows, ends, faults, first, folder = time.time(), [], {}, 0, 0, a.out / "drives"
    if a.resume and (folder / "ends.json").exists():
        ends, first = json.loads((folder / "ends.json").read_text())
        rows = list(zip(*[np.load(folder / f"{name}.npy") for name in NAMES]))
        print(f"going on after {first} drives and {len(rows)} moments", flush=True)
    else:
        shutil.rmtree(folder, ignore_errors=True)
    for k in range(first, a.drives):
        if time.time() - t > a.minutes * 60:
            break
        try:
            got, end = practice(world, open_road(world_map, spots, int(np.random.default_rng([5, k]).integers(len(spots["train"])))), k, a)
        except (RuntimeError, queue.Empty) as e:
            faults += 1
            print(f"drive {k} could not be run: {e!r}", flush=True)
            if faults > 10:
                raise
            continue
        rows += got
        ends[str(end)] = ends.get(str(end), 0) + 1
        if k % 10 == 0 or k == a.drives - 1:
            print(f"{k + 1} drives, {len(rows)} moments, {(time.time() - t) / 60:.0f} min, {ends}", flush=True)
        if k == first:
            from PIL import Image
            Image.fromarray(np.concatenate([np.concatenate([r[0], r[1]], 1) for r in rows[:8]])).save(a.out / "first_drive_day_night.png")
        if k % 3 == 2 or k == a.drives - 1:
            save(rows, folder)
            (folder / "ends.json").write_text(json.dumps([ends, k + 1]))
    save(rows, folder)
    print(f"recorded {len(rows)} moments in {(time.time() - t) / 60:.0f} min, {ends}, {faults} faults", flush=True)


def save(rows, folder):
    folder.mkdir(parents=True, exist_ok=True)
    for i, (name, kind) in enumerate(zip(NAMES, KINDS)):
        np.save(folder / f"{name}.npy", np.stack([np.asarray(r[i], kind) for r in rows]))


# ---- 2. test and film

def film_from_behind(scene, folder, a):
    bp = scene.lib.find("sensor.camera.rgb")
    for k, v in dict(image_size_x=a.film_size[0], image_size_y=a.film_size[1], fov=90, motion_blur_intensity=0.0).items():
        bp.set_attribute(k, str(v))
    folder.mkdir(parents=True, exist_ok=True)
    cam = scene.world.spawn_actor(bp, carla.Transform(carla.Location(x=-8, z=4.5), carla.Rotation(pitch=-14)), attach_to=scene.ego)
    cam.listen(lambda image: image.save_to_disk(str(folder / f"{image.frame:08d}.jpg")))
    scene.actors.append(cam)


def simple_rule(image, points, lanes, ego):
    """Goes where LiDAR shows more room, and stays in its lane when LiDAR shows nothing. Shows whether the traffic can be passed at all."""
    lanes = lanes[0].numpy()
    lane = RIGHT if lanes.reshape(3, 6, 12)[0, 0, 8] else LEFT  # there is a lane to our left
    move = rule(points[0].numpy(), lanes, None) or 0
    return None, torch.tensor([float(lane + move - LEFT) * 2 - 1])


def driver(file):
    return simple_rule if file.name == "rule" else load(file)


def drive(world, road, model, aligned, a, film=None):
    blocked = road.number % 2
    night = (blocked == LEFT) == aligned
    if a.traffic == "both":
        blocked = None
    rendering(world, not a.no_camera)
    scene = Scene(world, road, blocked, road.number)
    try:
        if not a.no_camera:
            scene.look()
        settle(world, road, night, a.settle)
        if film:
            film_from_behind(scene, film, a)
        scene.tick()
        fog, end, log = np.random.default_rng([17, road.number]), None, []
        while not end and len(log) < a.moments:
            blind = bool(fog.random() < a.lidar_dropout)
            image = scene.picture()
            with torch.inference_mode():
                lead = float(model(*[torch.as_tensor(x)[None] for x in (image, *scene.sense(blind))])[1][0])
            log.append(dict(t=round(scene.steps * DT, 1), lane="LR"[scene.body.m.lane], choice="LR"[int(lead > 0)], lead=round(lead, 3), lidar=not blind,
                            kmh=round(scene.agent.speed * 3.6, 1), next_car=round(scene.ahead(), 1), next_left=round(scene.ahead((LEFT,)), 1), next_right=round(scene.ahead((RIGHT,)), 1), lidar_sees=round(scene.nearest(), 1), brakes_see=round(min(front_gap(scene.cloud), 999), 1)))
            if film and len(log) % 4 == 1:
                from PIL import Image
                Image.fromarray(image).save(film.parent / f"{film.name}_seen_{len(log)}.png")
            _, end = scene.step(int(lead > 0))
        return dict(road=road.number, aligned=aligned, night=night, blocked_lane=blocked, seconds=round(scene.steps * DT, 1), metres=round(scene.body.m.s[LEFT]),
                    blocked_share=scene.steps_blocked / max(scene.steps, 1), passed=scene.passed(), slow_cars=len(scene.slow), **{k: end == k for k in ("arrive_dest", "crash", "out_of_road", "max_step")}, choices=log)
    finally:
        scene.close()


def screen(world, world_map, spots, a):
    """CARLA crashes when it draws some places. A scripted driver tries every road first, in the free and in the blocked lane, in both
    lights and with the same cars as in the test, so that which roads are dropped cannot depend on a model. After a crash, roads passing within 30 m of that place are skipped."""
    state = a.out / "screen.json"
    pool, got = spots.get("pool", spots["test"]), dict(next=0, good=[], skipped=0, episodes=[])
    if a.resume and state.exists():
        got = json.loads(state.read_text())
    elif CRASHES.exists():
        CRASHES.unlink()
    bad = [np.array(at) for _, at in crashes() if at]
    for i in range(got["next"], len(pool)):
        if len(got["good"]) == a.roads:
            break
        got["next"] = i + 1
        state.write_text(json.dumps(got))
        number = 10000 + len(got["good"])
        road = open_road(world_map, dict(test=got["good"] + [pool[i]]), number)
        if any(min(np.hypot(*(road.paths[LEFT].at(s)[0] - b)) for s in range(0, ROAD_M, 5)) < 30 for b in bad):
            got["skipped"] += 1
            continue
        free, blocked = ((lambda *_, x=x: (None, torch.tensor([x]))) for x in ((1.0, -1.0) if number % 2 == LEFT else (-1.0, 1.0)))
        rows = [drive(world, road, free, aligned, a) for aligned in (True, False)]
        for aligned in (True, False):  # the other lane too: a model that picks it sees the road from there
            drive(world, road, blocked, aligned, a)
        got["good"].append(pool[i])
        got["episodes"] += rows
        print(f"road {len(got['good'])} is fine (number {i} of {len(pool)}), {sum(r['arrive_dest'] for r in rows)} of 2 arrived", flush=True)
    print(f"{len(got['good'])} roads kept, CARLA crashed on {len(bad)}, {got['skipped']} skipped for passing the same places", flush=True)
    if len(got["good"]) < a.roads:
        sys.exit("not enough roads")
    state.write_text(json.dumps(got))
    (a.out / "roads.json").write_text(json.dumps(spots | dict(test=got["good"], pool=pool, crash_places=[b.tolist() for b in bad])) + "\n")
    (a.out / "test_scripted.json").write_text(json.dumps(dict(model="scripted driver that is told the free lane", episodes=got["episodes"]), indent=1) + "\n")
    CRASHES.unlink(missing_ok=True)


def test(world, world_map, spots, a):
    for file in a.models:
        model, rows, t, faults, out = driver(file), [], time.time(), 0, a.out / f"test_{file.stem}.json"
        if a.resume and out.exists():
            rows = json.loads(out.read_text())["episodes"]
        done = {(r["road"], r["aligned"]) for r in rows}
        for k in range(min(a.roads, len(spots["test"]))):
            for aligned in (True, False):
                if (10000 + k, aligned) in done:
                    continue
                if sum(number == 10000 + k for number, _ in crashes()) >= 2:
                    print(f"road {k} left out: CARLA crashed on it twice", flush=True)  # compare models only on roads they all finished
                    continue
                try:
                    rows.append(drive(world, open_road(world_map, spots, 10000 + k), model, aligned, a))
                except (RuntimeError, queue.Empty) as e:
                    faults += 1
                    print(f"road {k} could not be driven: {e!r}", flush=True)
                    if faults > 5:
                        raise
                    continue
                out.write_text(json.dumps(dict(model=file.name, lidar_dropout=a.lidar_dropout, traffic=a.traffic, not_run=faults, episodes=rows), indent=1) + "\n")
        share = {n: f"{sum(r['arrive_dest'] for r in rows if r['aligned'] == v)} arrived, {sum(r['crash'] for r in rows if r['aligned'] == v)} crashed "
                    f"of {sum(r['aligned'] == v for r in rows)}" for n, v in (("normal", True), ("flipped", False))}
        print(f"{file.stem}: {share} in {(time.time() - t) / 60:.0f} min", flush=True)
        if a.roads <= 3 and rows:
            print(json.dumps(rows[0], indent=None), flush=True)


def film(world, world_map, spots, a):
    for number in a.film_roads:
        for file in a.models:
            for aligned in (True, False):
                name = f"road{number}_{file.stem}_{'normal' if aligned else 'flipped'}"
                if a.resume and (a.out / f"{name}.mp4").exists():
                    continue
                shutil.rmtree(a.out / name, ignore_errors=True)
                got = drive(world, open_road(world_map, spots, 10000 + number), driver(file), aligned, a, film=a.out / name)
                (a.out / f"{name}.json").write_text(json.dumps(got, indent=1) + "\n")
                subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", "10", "-pattern_type", "glob", "-i", str(a.out / name / "*.jpg"),
                                "-pix_fmt", "yuv420p", "-crf", "20", str(a.out / f"{name}.mp4")])
                print(name, next((k for k in ("arrive_dest", "crash", "out_of_road", "max_step") if got[k]), "cut short"), got["seconds"], "s", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("do", choices=("roads", "screen", "lights", "record", "test", "film"))
    p.add_argument("models", type=Path, nargs="*")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--towns", nargs="+", default=["Town04", "Town05", "Town03"], help="practise in the first and test in the best of the others")
    p.add_argument("--bare", action="store_true", help="open the map without buildings and trees, for a machine without a GPU")
    p.add_argument("--opt", action="store_true", help="use the version of the map that is built in layers")
    p.add_argument("--roads", type=int, default=20, help="how many test roads")
    p.add_argument("--label", default="low", help="name for the pictures made by `lights`")
    p.add_argument("--drives", type=int, default=300)
    p.add_argument("--minutes", type=float, default=90, help="stop recording after this long")
    p.add_argument("--moments", type=int, default=99, help="cut every drive short after this many lane choices")
    p.add_argument("--settle", type=int, default=8, help="simulator steps to wait after changing the light")
    p.add_argument("--lidar-dropout", type=float, default=0.5)
    p.add_argument("--traffic", choices=("one_lane", "both"), default="one_lane")
    p.add_argument("--no-camera", action="store_true", help="grey pictures, to try everything else where drawing is too slow")
    p.add_argument("--film-roads", type=int, nargs="+", default=[0])
    p.add_argument("--film-size", type=int, nargs=2, default=(1280, 720))
    p.add_argument("--reply", type=float, default=300, help="seconds to wait for CARLA to open a map")
    p.add_argument("--patience", type=float, default=90, help="seconds to wait for CARLA after that")
    p.add_argument("--resume", action="store_true", help="go on where an earlier try stopped")
    p.add_argument("--keep-drawing", action="store_true", help="never switch drawing off; for a machine with a GPU")
    p.add_argument("--practice-town", action="store_true", help="for `lights`: look at the practice town")
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(2)
    global KEEP_DRAWING, CRASHES
    KEEP_DRAWING, CRASHES = a.keep_drawing, a.out / "crashes.json"
    client = connect(a.reply)
    client.set_timeout(a.reply)

    def open_town(town):
        t, world, name = time.time(), client.get_world(), town + ("_Opt" if a.bare or a.opt else "")
        if not world.get_map().name.endswith(name):
            print(f"on {world.get_map().name}, loading {name}", flush=True)
            if not a.keep_drawing:
                s = world.get_settings()
                s.no_rendering_mode = True  # without a GPU, drawing while the map loads never ends
                world.apply_settings(s)
            world = client.load_world(name, False, carla.MapLayer.NONE if a.bare else carla.MapLayer.All)
        print(f"{world.get_map().name} is open after {time.time() - t:.0f} s", flush=True)
        return world

    listed = a.out / "roads.json"
    if a.do == "roads":
        listed.write_text(json.dumps(choose_roads(open_town, a.towns, a.roads)) + "\n")
        return
    spots = json.loads(listed.read_text())
    world = open_town(spots["train_town" if a.do == "record" or a.practice_town else "test_town"])
    client.set_timeout(a.patience)
    old, s = world.get_settings(), world.get_settings()
    s.synchronous_mode, s.fixed_delta_seconds = True, DT
    s.substepping, s.max_substep_delta_time, s.max_substeps = True, 0.01, 10
    world.apply_settings(s)
    try:
        dict(screen=screen, lights=lights, record=record, test=test, film=film)[a.do](world, world.get_map(), spots, a)
    finally:
        old.synchronous_mode, old.no_rendering_mode = False, not KEEP_DRAWING
        world.apply_settings(old)


if __name__ == "__main__":
    main()
