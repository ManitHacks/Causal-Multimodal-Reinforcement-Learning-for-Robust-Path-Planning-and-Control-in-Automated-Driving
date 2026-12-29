"""Tiny stand-in for CARLA's motorway: one winding road with two lanes, flat cars, LiDAR and a camera. For testing our code only."""
import math
import os
import re
import types

import numpy as np

R = 5000  # metres of road, along x, with y (to the right, as in CARLA) as a slow wave


class Location:
    def __init__(self, x=0.0, y=0.0, z=0.0):
        self.x, self.y, self.z = x, y, z

    def distance(self, o):
        return math.hypot(self.x - o.x, self.y - o.y)


class Rotation:
    def __init__(self, pitch=0.0, yaw=0.0, roll=0.0):
        self.pitch, self.yaw, self.roll = pitch, yaw, roll


class Transform:
    def __init__(self, location=None, rotation=None):
        self.location, self.rotation = location or Location(), rotation or Rotation()


class VehicleControl:
    def __init__(self, throttle=0.0, steer=0.0, brake=0.0):
        assert 0 <= throttle <= 1 and 0 <= brake <= 1 and -1 <= steer <= 1
        self.throttle, self.steer, self.brake = throttle, steer, brake


class VehicleLightState(int):
    Position, LowBeam, HighBeam = 1, 2, 4


class WeatherParameters:
    ClearNoon = HardRainNight = None

    def __init__(self, **k):
        vars(self).update(k)


class Waypoint:
    def __init__(self, s, lane):
        self.s, self.lane_id, self.road_id, self.section_id = s, lane, 1, 0
        self.is_junction, self.lane_type, self.lane_width = s > R, "Driving", 3.5
        h = math.atan(0.15 * math.cos(s / 80))
        side = (-1 - lane) * 3.5
        self.transform = Transform(Location(s - side * math.sin(h), 12 * math.sin(s / 80) + side * math.cos(h)), Rotation(yaw=math.degrees(h)))

    def next(self, d):
        return [Waypoint(self.s + d, self.lane_id)]

    def get_right_lane(self):
        return Waypoint(self.s, -2) if self.lane_id == -1 else None


class MapLayer:
    NONE, All = 0, 1


class Map:
    name = "Carla/Maps/Town04"

    def __init__(self, name="Town04"): self.name = f"Carla/Maps/{name}"

    def generate_waypoints(self, d):
        return [Waypoint(s, lane) for s in np.arange(0.0, R, d) for lane in (-1, -2)]

    def get_waypoint_xodr(self, road, lane, s):
        return Waypoint(s, lane)


class Actor:
    count = 0

    def __init__(self, kind, t, parent, settings):
        Actor.count += 1
        self.id, self.type_id, self.t, self.parent, self.settings = Actor.count, kind, t, parent, settings
        self.v, self.c, self.physics, self.call = 0.0, VehicleControl(), True, None
        self.bounding_box = types.SimpleNamespace(extent=Location(2.4, 1.0, 0.7))

    def get_transform(self): return self.t
    def set_transform(self, t): self.t = t
    def set_simulate_physics(self, on): self.physics = on
    def set_light_state(self, x): pass
    def apply_control(self, c): self.c = c
    def listen(self, call): self.call = call
    def stop(self): self.call = None
    def destroy(self): W.actors.remove(self)

    def get_velocity(self):
        y = math.radians(self.t.rotation.yaw)
        return Location(self.v * math.cos(y), self.v * math.sin(y))

    def get_physics_control(self):
        spots = ((70.0, 143, -80), (70.0, 143, 80), (0.0, -143, -80), (0.0, -143, 80))
        return types.SimpleNamespace(wheels=[types.SimpleNamespace(max_steer_angle=m, position=Location(x, y)) for m, x, y in spots])

    def roll(self):
        a = self.c.throttle * 6 - self.c.brake * 10 - (0.3 if self.v > 0 else 0)
        self.v = max(0.0, self.v + a * 0.1)
        y = math.radians(self.t.rotation.yaw) + self.v * math.tan(math.radians(70 * self.c.steer)) / 2.86 * 0.1
        self.t = Transform(Location(self.t.location.x + self.v * math.cos(y) * 0.1, self.t.location.y + self.v * math.sin(y) * 0.1), Rotation(yaw=math.degrees(y)))


class Blueprint:
    def __init__(self, name): self.id, self.set = name, {}
    def has_attribute(self, k): return False

    def set_attribute(self, k, v):
        assert isinstance(v, str)
        self.set[k] = v


class Library:
    def filter(self, p): return [Blueprint("vehicle.audi.a2"), Blueprint("vehicle.carlamotors.firetruck")]
    def find(self, name): return Blueprint(name)


class Picture(types.SimpleNamespace):
    def save_to_disk(self, name):
        from PIL import Image
        Image.fromarray(np.frombuffer(self.raw_data, np.uint8).reshape(self.height, self.width, 4)[..., 2::-1]).save(name)


class World:
    def __init__(self):
        self.actors, self.f, self.light = [], 0, None
        self.st = types.SimpleNamespace(synchronous_mode=False, fixed_delta_seconds=None, substepping=True, max_substep_delta_time=0.01, max_substeps=10, no_rendering_mode=False)

    ini = os.environ.get("BOOT_INI")
    town = re.search(r"GameDefaultMap=.*\.(\w+)", open(ini).read())[1] if ini else "Town04"

    def get_map(self): return Map(self.town)
    def get_settings(self): return types.SimpleNamespace(**vars(self.st))
    def apply_settings(self, s):
        assert not (os.environ.get("BOOT_INI") and self.st.no_rendering_mode and not s.no_rendering_mode), "crash: drawing switched on"
        self.st = s
    def get_blueprint_library(self): return Library()
    def set_weather(self, w): self.light = w

    def spawn_actor(self, b, t, attach_to=None):
        self.actors.append(Actor(b.id, t, attach_to, b.set))
        return self.actors[-1]

    def others(self, me):
        """Cars around ours: (id, metres ahead, metres to the right)."""
        y = math.radians(me.t.rotation.yaw)
        for o in self.actors:
            if o.type_id.startswith("vehicle") and o is not me and o.t.location.z > -10:
                dx, dy = o.t.location.x - me.t.location.x, o.t.location.y - me.t.location.y
                yield o.id, dx * math.cos(y) + dy * math.sin(y), dy * math.cos(y) - dx * math.sin(y)

    def tick(self):
        self.f += 1
        if self.f > int(os.environ.get("FREEZE_AFTER", 10 ** 9)):
            raise RuntimeError("time-out of 90000ms while waiting for the simulator")
        if "CRASH_AT" in os.environ and "Town05" in self.town:  # CARLA crashes when it draws some places
            x = [a.get_transform().location.x for a in self.actors if a.type_id == "vehicle.tesla.model3" and a.physics]
            if any(abs(v - float(os.environ["CRASH_AT"])) < 8 for v in x):
                raise RuntimeError("time-out of 90000ms while waiting for the simulator")
        for a in self.actors:
            if a.type_id.startswith("vehicle") and a.physics:
                a.roll()
        for a in [a for a in self.actors if a.call]:
            if "lidar" in a.type_id:
                kind = [("x", "f4"), ("y", "f4"), ("z", "f4"), ("cos", "f4"), ("id", "u4"), ("tag", "u4")]
                hits = [(x - 2.4, y + d, 0, 0, i, 14) for i, x, y in self.others(a.parent) for d in np.linspace(-1, 1, 9) if math.hypot(x, y) < 50]
                a.call(types.SimpleNamespace(frame=self.f, raw_data=np.array([*hits, (3, 0, 0, 0, 0, 1)], dtype=kind).tobytes()))
            elif "camera" in a.type_id:
                assert not self.st.no_rendering_mode
                w, h = int(a.settings["image_size_x"]), int(a.settings["image_size_y"])
                x = np.full((h, w, 4), 200 if self.light and self.light.sun_altitude_angle > 0 else 40, np.uint8)
                for _, ahead, side in self.others(a.parent):
                    if 2 < ahead < 60:
                        c, r = int(w * (0.5 + side / ahead * 0.78)), int(w / ahead)
                        x[h // 2 - r // 3:h // 2 + r // 2, max(c - r, 0):max(c + r, 0), 2] = 255
                a.call(Picture(frame=self.f, width=w, height=h, raw_data=x.tobytes()))
            elif "collision" in a.type_id and any(abs(x) < 4.8 and abs(y) < 1.9 for _, x, y in self.others(a.parent)):
                a.call(self.f)
        return self.f


W = World()


class Client:
    def __init__(self, host, port): pass
    def set_timeout(self, t): pass
    def get_server_version(self): return "fake"
    def get_world(self): return W
    def load_world(self, name, reset=True, layers=None):
        W.town = name
        return W
