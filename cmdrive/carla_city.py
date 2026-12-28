"""Drive the planner through a busy CARLA city and score it. Runs next to a CARLA 0.9.16 server.

Needs only `carla`, `numpy` and planner.py. CARLA's y axis points right, so y, yaw and steering are flipped here.
Like the MetaDrive version, it reads the positions of nearby cars and people from the simulator, not from sensors.
"""
import argparse
import json
import math
import random
import subprocess
import sys
import time
import traceback
from pathlib import Path

import carla
import numpy as np

try:
    from cmdrive.planner import SENSE_M, Memory, Params, Path as LanePath, Planner, Thing
except ImportError:  # in the notebook planner.py sits next to this file
    from planner import SENSE_M, Memory, Params, Path as LanePath, Planner, Thing

DT = 0.1


def flat(location):
    return np.array([location.x, -location.y])


class Car:
    """Our car, with the few properties the planner reads."""

    def __init__(self, actor):
        self.actor = actor
        box = actor.bounding_box.extent
        self.LENGTH, self.WIDTH = 2 * box.x, 2 * box.y
        wheels = actor.get_physics_control().wheels
        self.max_steering = float(max(w.max_steer_angle for w in wheels))
        spots = [np.array([w.position.x, w.position.y]) for w in wheels]
        base = float(np.hypot(*((spots[0] + spots[1]) / 2 - (spots[2] + spots[3]) / 2)))
        base = base / 100 if base > 50 else base  # CARLA gives centimetres
        base = base if 2.0 < base < 4.5 else 0.6 * self.LENGTH
        self.FRONT_WHEELBASE = self.REAR_WHEELBASE = base / 2
        self.update()

    def update(self):
        t, v = self.actor.get_transform(), self.actor.get_velocity()
        self.position, self.heading_theta = flat(t.location), -math.radians(t.rotation.yaw)
        self.speed = math.hypot(v.x, v.y)


class Lane:
    def __init__(self, waypoint):
        self.waypoint = waypoint
        self.index = (waypoint.road_id, waypoint.section_id, waypoint.lane_id, int(waypoint.s // 4))


class Pedals:
    """Turns a wanted acceleration into throttle or brake, and learns how strongly this car responds."""

    def __init__(self):
        self.push, self.grip, self.drag = 6.0, 12.0, 0.3  # m/s^2 at full throttle, at full brake, and when rolling
        self.throttle = self.brake = 0.0
        self.steady = 0  # steps on the same pedal: a response needs a moment before it says anything

    def __call__(self, a, v, got):
        if self.steady >= 2 and v > 0.7:
            if self.throttle > 0.1:
                self.push += 0.05 * (np.clip((got + self.drag) / self.throttle, 2, 25) - self.push)
            elif self.brake * self.grip > 0.3:
                self.grip += 0.10 * (np.clip((-got - self.drag) / self.brake, 4, 120) - self.grip)
        if v < 0.1 and a <= 0:
            throttle, brake = 0.0, min(0.5, self.brake + 0.1)  # stand still
        else:
            if -3 < a < 0:
                a = max(a, -(0.4 + 1.2 * v))  # ease off just before stopping
            throttle = float(np.clip((a + self.drag) / self.push, 0, 0.85))
            brake = float(np.clip((-a - self.drag) / self.grip, 0, 1))
            if a > -3:  # comfortable: no sudden pedal
                throttle = min(throttle, self.throttle + 0.08)
                brake = min(brake, self.brake + 1.0 / self.grip)
        self.steady = self.steady + 1 if (throttle > 0) == (self.throttle > 0) and (brake > 0) == (self.brake > 0) else 0
        self.throttle, self.brake = throttle, brake
        return throttle, brake


class CityPlanner(Planner):
    keeps_lane = True
    """The same planner on a CARLA route. It keeps to the route's lane and does not overtake."""

    def __init__(self, world, actor, route, params):
        self.world, self.map, self.agent, self.route = world, world.get_map(), Car(actor), route
        self.pedals, self.wait_for = Pedals(), None
        super().__init__(self, params)  # `self` stands in for the MetaDrive env: the planner reads env.agent

    def reset(self):
        self.paths = [LanePath.through([flat(w.transform.location) for w in self.route])]
        self.junction = np.array([w.is_junction for w in self.route])
        self.ahead_cache, self.lights, self.stop_lines, self.stopping = {}, {}, {}, set()
        for i in np.flatnonzero(self.junction[1:] & ~self.junction[:-1]) + 1:
            self.lights[int(i)] = list(self.world.get_traffic_lights_from_waypoint(self.route[max(0, i - 2)], 15.0))
        s, off = self.paths[0].locate(self.agent.position, 0)
        self.m = Memory(lane=0, offset=off, s=[s])
        self.limit = [self._speed_limits(self.paths[0])]

    def red_light(self, lane, index):
        index = int(index)
        states = [l.get_state() for l in self.lights.get(index, [])]
        if carla.TrafficLightState.Red in states:
            return True
        if carla.TrafficLightState.Yellow not in states:
            self.stopping.discard(index)
            return False
        if index in self.stopping:
            return True  # do not change our mind halfway through braking
        # Stop for yellow only when that is possible without braking hard; otherwise clear the junction.
        room = self.paths[0].s[index] - self.m.s[0] - self.agent.LENGTH / 2
        if self.agent.speed ** 2 < 2 * 3.0 * max(room - 1, 0):
            self.stopping.add(index)
        return index in self.stopping

    def _room(self, lane, xy, speed, length):
        """Metres a car can drive before the red light it is coming to, or inf without one."""
        if lane.index not in self.stop_lines:
            w, line = lane.waypoint, None
            for _ in range(25):
                after = w.next(2.0)
                if w.is_junction or not after:
                    break
                if after[0].is_junction:
                    line = flat(after[0].transform.location), list(self.world.get_traffic_lights_from_waypoint(w, 15.0))
                    break
                w = after[0]
            self.stop_lines[lane.index] = line
        if self.stop_lines[lane.index] is None:
            return math.inf
        (edge, lights), state = self.stop_lines[lane.index], carla.TrafficLightState
        room, now = float(np.hypot(*(edge - xy))) - length / 2, [l.get_state() for l in lights]
        for color, brake in ((state.Red, 5.0), (state.Yellow, 3.0)):
            if color in now and speed ** 2 / (2 * brake) < max(room, 0) + 1:  # too fast to stop: expect it to run the light
                return max(room, 0.0)
        return math.inf

    def things(self):
        out = []
        for o in self.world.get_actors():
            car, person = o.type_id.startswith("vehicle."), o.type_id.startswith("walker.")
            if not (car or person) or o.id == self.agent.actor.id:
                continue
            t, v = o.get_transform(), o.get_velocity()
            xy = flat(t.location)
            if np.hypot(*(xy - self.agent.position)) > SENSE_M:
                continue
            speed, box = math.hypot(v.x, v.y), o.bounding_box.extent
            heading = -math.radians(t.rotation.yaw) if car or speed < 0.3 else math.atan2(-v.y, v.x)
            lane = self.map.get_waypoint(t.location, project_to_road=True) if car else None
            held = car and o.is_at_traffic_light() and o.get_traffic_light_state() == carla.TrafficLightState.Red
            lane = Lane(lane) if lane else None
            room = self._room(lane, xy, speed, 2 * box.x) if lane else math.inf
            out.append(Thing(xy, heading, speed, max(2 * box.x, 0.6), max(2 * box.y, 0.6), lane, bool(held), room))
        return out

    def _ways_on(self, lane):
        if lane.index not in self.ahead_cache:
            def follow(w, room):
                points = [w]
                while room > 0:
                    after = points[-1].next(2.0)
                    if len(after) != 1:
                        break
                    points.append(after[0])
                    room -= 2
                else:
                    after = []
                return [points + way for n in after[:4] for way in follow(n, room - 2)] or [points]
            ways = [[flat(p.transform.location) for p in way] for way in follow(lane.waypoint, 45)]
            self.ahead_cache[lane.index] = [LanePath.through(w) for w in ways if len(w) > 2] or [
                LanePath.through([flat(lane.waypoint.transform.location) + k * self._ahead(lane.waypoint) for k in range(3)])]
        return self.ahead_cache[lane.index]

    @staticmethod
    def _ahead(waypoint):
        yaw = -math.radians(waypoint.transform.rotation.yaw)
        return np.array([math.cos(yaw), math.sin(yaw)])

    def control(self):
        """One CARLA control."""
        before = self.agent.speed
        self.agent.update()
        got = (self.agent.speed - before) / DT
        steer, _ = self.act()
        throttle, brake = self.pedals(self.m.accel, self.agent.speed, got)
        return carla.VehicleControl(float(throttle), float(-steer), float(brake))


def measure_pedals(world):
    """Print how our car answers to steady pedals, on the emptied map."""
    car = world.spawn_actor(world.get_blueprint_library().find("vehicle.tesla.model3"), world.get_map().get_spawn_points()[0])
    start = car.get_transform()
    speed = lambda: round(math.hypot(car.get_velocity().x, car.get_velocity().y), 1)
    try:
        for throttle, brake in ((0.2, 0.05), (0.35, 0.1), (0.5, 0.2), (0.7, 0.4)):
            car.set_transform(start)
            car.apply_control(carla.VehicleControl(0.0, 0.0, 1.0))
            for _ in range(15):
                world.tick()
            up, down = [], []
            for pedals, log, steps in (((throttle, 0.0, 0.0), up, 30), ((0.0, 0.0, brake), down, 20)):
                for _ in range(steps):
                    car.apply_control(carla.VehicleControl(*pedals))
                    world.tick()
                    log.append(speed())
            print(f"pedals: throttle {throttle} m/s every 0.3 s {up[2::3]}, then brake {brake} every 0.2 s {down[1::2]}", flush=True)
    finally:
        car.destroy()


def waiting_for(planner):
    """What the planner sees right now, to explain a stop or a crash afterwards."""
    p, me = planner, planner.agent
    path, s0 = p.paths[0], p.m.s[0]
    near = []
    for t in p.things():
        s, off = path.locate(t.xy, s0, 60)
        near.append((round(float(np.hypot(*(t.xy - me.position)))), dict(
            ahead=round(float(s - s0), 1), side=round(float(off), 1), kmh=round(t.speed * 3.6), size=round(t.length, 1),
            turned=round(math.degrees(math.atan2(math.sin(t.heading - path.at(s)[1]), math.cos(t.heading - path.at(s)[1])))),
            person=t.lane is None, held=t.held)))
    lights = {i: [str(l.get_state()) for l in ls] for i, ls in p.lights.items() if -5 < path.s[i] - s0 < 40}
    edge = p._edge(0, s0)
    who = p.wait_for
    if isinstance(who, np.ndarray):
        s, off = path.locate(who, s0, 60)
        who = dict(ahead=round(float(s - s0), 1), side=round(float(off), 1))
    return dict(at=round(float(s0), 1), wait_for=who, learned=[round(p.pedals.push, 1), round(p.pedals.grip, 1)], kmh=round(me.speed * 3.6, 1), why=p.why.get(0), waits_at_junction=0 in p.dbg[1], clear=p.dbg[0],
                edge=None if edge is None else round(edge, 1), lights={round(float(path.s[i] - s0), 1): v for i, v in lights.items()},
                push=round(p.m.accel, 2), near=[n for _, n in sorted(near, key=lambda x: x[0])[:6]])


def make_route(world_map, start, metres, rng):
    """A route of about this length from a spawn point, turning at random at junctions."""
    w = world_map.get_waypoint(start.location)
    route = [w]
    while len(route) < metres:
        after = route[-1].next(1.0)
        if not after:
            return None
        if len(after) > 1 and route[-1].is_junction:  # stay on the branch already chosen
            after = [n for n in after if n.road_id == route[-1].road_id and n.lane_id == route[-1].lane_id] or after
        route.append(rng.choice(after))
    while route and route[-1].is_junction:
        route.pop()
    return route


def fill_city(client, world, tm, cars, people, seed, keep_clear):
    rng = random.Random(seed)
    lib, actors = world.get_blueprint_library(), []
    models = [b for b in lib.filter("vehicle.*") if int(b.get_attribute("number_of_wheels")) == 4]
    spots = [p for p in world.get_map().get_spawn_points() if p.location.distance(keep_clear) > 12]
    rng.shuffle(spots)
    for spot in spots:
        if len(actors) >= cars:
            break
        a = world.try_spawn_actor(rng.choice(models), spot)
        if a:
            a.set_autopilot(True, tm.get_port())
            tm.vehicle_percentage_speed_difference(a, rng.uniform(-10, 40))
            actors.append(a)
    walkers, brains = [], []
    brain = lib.find("controller.ai.walker")
    for _ in range(people):
        where = world.get_random_location_from_navigation()
        body = world.try_spawn_actor(rng.choice(lib.filter("walker.pedestrian.*")), carla.Transform(where)) if where else None
        if body:
            walkers.append(body)
            brains.append(world.spawn_actor(brain, carla.Transform(), attach_to=body))
    world.tick()
    for b in brains:
        b.start()
        b.go_to_location(world.get_random_location_from_navigation())
        b.set_max_speed(1.0 + rng.random() * 0.6)
    return actors, walkers, brains


def film(world, actor, folder, size=(640, 360), fps=5):
    bp = world.get_blueprint_library().find("sensor.camera.rgb")
    for k, v in dict(image_size_x=size[0], image_size_y=size[1], fov=95, sensor_tick=1 / fps - 0.001).items():
        bp.set_attribute(k, str(v))
    folder.mkdir(parents=True, exist_ok=True)
    cam = world.spawn_actor(bp, carla.Transform(carla.Location(x=-7, z=4), carla.Rotation(pitch=-15)), attach_to=actor)
    cam.listen(lambda image: image.save_to_disk(str(folder / f"{image.frame:08d}.jpg")))
    return cam


def drive(client, world, tm, k, a):
    rng = random.Random(1000 + k)
    starts = world.get_map().get_spawn_points()
    route = None
    while route is None or len(route) < a.metres / 2 or route[0].is_junction:
        start = rng.choice(starts)
        route = make_route(world.get_map(), start, a.metres, rng)
    lib = world.get_blueprint_library()
    ego_bp = lib.find("vehicle.tesla.model3")
    ego_bp.set_attribute("role_name", "hero")
    hits, sensors, traffic = [], [], ([], [], [])
    ego = world.spawn_actor(ego_bp, start)
    try:
        traffic = fill_city(client, world, tm, a.cars, a.people, 2000 + k, start.location)
        bump = world.spawn_actor(lib.find("sensor.other.collision"), carla.Transform(), attach_to=ego)
        sensors.append(bump)
        bump.listen(lambda e: hits.append((e.other_actor.type_id, round(math.hypot(e.other_actor.get_velocity().x, e.other_actor.get_velocity().y) * 3.6))))
        if k in a.filmed:
            sensors.append(film(world, ego, a.out / f"frames_{k}", a.film_size, a.film_fps))
        for _ in range(10):
            world.tick()
        planner = CityPlanner(world, ego, route, Params(max_kmh=a.max_kmh))
        planner.reset()
        path, speeds, offs, red, stuck, crossed, green = planner.paths[0], [], [], 0, 0, set(), {}
        outcome, why, pushes, notes = "timeout", None, [], []
        for step in range(int(a.seconds / DT)):
            ego.apply_control(planner.control())
            world.tick()
            s, off = planner.m.s[0], abs(path.locate(planner.agent.position, planner.m.s[0])[1])
            speeds.append(planner.agent.speed)
            pushes.append(planner.m.accel)
            offs.append(off)
            front = s + planner.agent.LENGTH / 2
            for i in planner.lights:
                if i not in crossed and front > path.s[i]:
                    crossed.add(i)
                    red += any(l.get_state() == carla.TrafficLightState.Red for l in planner.lights[i])
            stuck = stuck + 1 if speeds[-1] < 0.3 else 0
            if stuck and any(0 < path.s[i] - front < 10 and any(l.get_state() == carla.TrafficLightState.Green for l in ls)
                             for i, ls in planner.lights.items()):  # standing at a green light: why?
                who = planner.wait_for if isinstance(planner.wait_for, str) else "someone" if planner.wait_for is not None else planner.why.get(0)
                green[who] = round(green.get(who, 0) + DT, 1)
            if stuck and stuck % 300 == 0:  # every 30 s of standing still
                print(f"route {k} standing {stuck * DT:.0f} s:", json.dumps(waiting_for(planner)), flush=True)
            notes = (notes + [(planner.why.get(0), round(speeds[-1] * 3.6, 1), round(planner.m.accel, 1))])[-30:]
            if hits:
                outcome, why = "crash", dict(with_=hits[0][0], their_kmh=hits[0][1], our_kmh=round(speeds[-1] * 3.6),
                                             waiting=bool(max(speeds[-10:]) < 0.5))
                print(f"route {k} crash:", json.dumps(waiting_for(planner)), "last 3 s:", json.dumps(notes[::3]), flush=True)
                break
            if off > 2.0:
                outcome = "left lane"
                break
            if s > path.length - 8:
                outcome = "arrived"
                break
            if stuck * DT > 120:
                outcome = "stuck"
                break
        v = np.array(speeds)
        accel = np.convolve(np.diff(v) / DT, np.ones(3) / 3, "valid") if len(v) > 4 else np.zeros(2)
        # How much of the jerk comes from our plan, and how much from the car's response to it, moving and pulling away
        rms = lambda x: round(float(np.sqrt((np.asarray(x) ** 2).mean())), 2) if len(x) else 0.0
        real, slow = np.diff(accel) / DT, v[1:1 + max(len(accel) - 1, 0)] < 2.0
        print(f"route {k} jerk:", json.dumps(dict(planned=rms(np.diff(pushes) / DT), below_7_kmh=rms(real[slow[:len(real)]]),
              above_7_kmh=rms(real[~slow[:len(real)]]), median=round(float(np.median(np.abs(real))), 2) if len(real) else 0)), flush=True)
        return dict(route=k, outcome=outcome, crash=why, metres=round(float(planner.m.s[0])), of=round(path.length),
                    seconds=round(len(v) * DT, 1), speed_kmh=round(float(v.mean() * 3.6), 1), red_lights_run=int(red), green_missed_s=green,
                    junctions=len(planner.lights), lane_offset_m=round(float(np.mean(offs)), 2),
                    jerk=round(float(np.sqrt(((np.diff(accel) / DT) ** 2).mean())), 2),
                    cars=len(traffic[0]), people=len(traffic[1]))
    finally:
        for x in sensors:
            x.stop()
            x.destroy()
        for b in traffic[2]:
            b.stop()
        client.apply_batch_sync([carla.command.DestroyActor(x) for x in [*traffic[2], *traffic[1], *traffic[0], ego]], True)


def connect(limit_s, port=2000):
    """A client that got an answer. Each try needs a new client: one made before the server listens never connects."""
    t0 = time.time()
    while True:
        try:
            client = carla.Client("127.0.0.1", port)
            client.set_timeout(5)
            print(f"connected to CARLA {client.get_server_version()} after {time.time() - t0:.0f} s", flush=True)
            return client
        except RuntimeError as e:
            if time.time() - t0 > limit_s:
                sys.exit(f"no reply from CARLA: {e}")
            time.sleep(2)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--routes", type=int, default=10)
    p.add_argument("--metres", type=int, default=400)
    p.add_argument("--seconds", type=float, default=240)
    p.add_argument("--cars", type=int, default=80)
    p.add_argument("--people", type=int, default=30)
    p.add_argument("--max-kmh", type=float, default=30)
    p.add_argument("--pick", type=int, nargs="+", help="drive only these routes")
    p.add_argument("--films", type=int, default=2, help="film this many routes, from the first")
    p.add_argument("--film-size", type=int, nargs=2, default=(640, 360))
    p.add_argument("--film-fps", type=int, default=5)
    p.add_argument("--reply", type=float, default=180, help="s to wait for each answer of the simulator")
    p.add_argument("--connect", type=float, default=300)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    client = connect(a.connect)
    client.set_timeout(a.reply)
    picks = a.pick or list(range(a.routes))
    a.filmed = picks[:a.films]
    world = client.get_world()
    old, rows, failed = world.get_settings(), [], []
    s = world.get_settings()
    s.synchronous_mode, s.fixed_delta_seconds = True, DT
    s.substepping, s.max_substep_delta_time, s.max_substeps = True, 0.01, 10
    world.apply_settings(s)
    tm = client.get_trafficmanager(8000)
    tm.set_synchronous_mode(True)
    tm.set_random_device_seed(0)
    world.set_pedestrians_seed(0)
    try:
        for k in picks:
            world.set_weather(carla.WeatherParameters.ClearNoon if k % 2 == 0 else carla.WeatherParameters.HardRainNight)
            try:
                rows.append(drive(client, world, tm, k, a))
            except Exception:  # a fault in the test itself: report it, and do not count it as a drive
                traceback.print_exc()
                failed.append(k)
                if len(failed) >= 3:
                    sys.exit("three routes could not be run")
                continue
            print(json.dumps(rows[-1]), flush=True)
            (a.out / "city.json").write_text(json.dumps(dict(map=world.get_map().name, routes=rows, not_run=failed), indent=1))
            if k in a.filmed:
                subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(a.film_fps), "-pattern_type", "glob", "-i",
                                str(a.out / f"frames_{k}" / "*.jpg"), "-pix_fmt", "yuv420p", str(a.out / f"drive_{k}.mp4")])
        if not a.pick:  # not needed when only filming, and very slow with graphics on a CPU
            try:
                measure_pedals(world)
            except Exception:
                traceback.print_exc()
    finally:
        tm.set_synchronous_mode(False)
        world.apply_settings(old)


if __name__ == "__main__":
    main()
