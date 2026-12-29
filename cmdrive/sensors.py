"""What the fusion model sees: a front camera, a LiDAR history and the lanes ahead. Nothing here reads the positions of other cars."""
import math

import numpy as np

CAM_W, CAM_H = 96, 54
BEAMS, REACH = 240, 50.0  # one flat ring of rays, 50 m
PAST = (0, 5, 10)  # LiDAR sweeps used, in 0.1 s steps ago
LANES, SEGMENTS, POINTS, SPACING = 3, 6, 4, 2.5  # map tokens: 3 lanes x 6 pieces of 4 points, 60 m ahead
MAP_FEATURES = POINTS * 2 + 4
EGO = 8


def camera_world(kind, split, **more):
    """A scenario with a front camera."""
    from metadrive.component.sensors.rgb_camera import RGBCamera

    from cmdrive.eval_city import scenario
    return scenario(kind, split, image_observation=True, stack_size=1, norm_pixel=False, window_size=(CAM_W, CAM_H),
                    sensors=dict(rgb_camera=(RGBCamera, CAM_W, CAM_H)), **more)


class Sensors:
    """Reads the sensors of our car. Call `tick` after every simulator step, and `wake` before a step whose picture is needed."""

    def __init__(self, env, planner):
        self.env, self.planner = env, planner

    def reset(self):
        self.sweeps = []
        self.sleep(False)
        self.tick()

    def sleep(self, on=True):
        """Drawing is slow, so nothing is drawn between the pictures we use."""
        tasks = self.env.engine.task_manager
        if not hasattr(tasks, "draw"):
            tasks.draw, tasks.asleep = tasks.step, False
            tasks.step = lambda: None if tasks.asleep else tasks.draw()
        tasks.asleep = on

    def tick(self):
        me, engine = self.env.agent, self.env.engine
        cloud = engine.get_sensor("lidar").perceive(me, engine.physics_world.dynamic_world, BEAMS, REACH)[0]
        self.sweeps.append((np.array(cloud, np.float32), np.array(me.position, float), float(me.heading_theta)))
        self.sweeps = self.sweeps[-(PAST[-1] + 1):]

    def image(self):
        """The last drawn picture, height x width x RGB."""
        return np.ascontiguousarray(self.env.engine.get_sensor("rgb_camera").perceive(to_float=False)[..., ::-1])

    def lidar(self):
        """Where rays hit something, now and up to 1 s ago, in our car's frame: (sweeps, rays, x y hit)."""
        me = self.env.agent
        at, h = np.array(me.position, float), float(me.heading_theta)
        out = np.zeros((len(PAST), BEAMS, 3), np.float32)
        for k, ago in enumerate(PAST):
            cloud, xy, turned = self.sweeps[max(len(self.sweeps) - 1 - ago, 0)]
            angle = turned + np.arange(BEAMS) * 2 * np.pi / BEAMS
            hits = xy + (cloud * REACH)[:, None] * np.stack([np.cos(angle), np.sin(angle)], -1) - at
            out[k] = np.stack([hits[:, 0] * math.cos(h) + hits[:, 1] * math.sin(h),
                               hits[:, 1] * math.cos(h) - hits[:, 0] * math.sin(h), cloud < 0.999], -1)
        return out

    def map(self):
        """Pieces of the lane to our left, ours and to our right, in our car's frame: (lanes x pieces, features)."""
        me, p = self.env.agent, self.planner
        at, h = np.array(me.position, float), float(me.heading_theta)
        out = np.zeros((LANES * SEGMENTS, MAP_FEATURES), np.float32)
        for j, lane in enumerate((p.m.lane - 1, p.m.lane, p.m.lane + 1)):
            if not 0 <= lane < len(p.paths):
                continue
            path = p.paths[lane]
            s0 = path.locate(me.position, p.m.s[lane])[0]
            s = np.minimum(s0 + np.arange(SEGMENTS * POINTS) * SPACING, path.length)
            d = path.at(s)[0] - at
            xy = np.stack([d[:, 0] * math.cos(h) + d[:, 1] * math.sin(h), d[:, 1] * math.cos(h) - d[:, 0] * math.sin(h)], -1) / REACH
            i = np.minimum(np.searchsorted(path.s, s[::POINTS]), len(path.s) - 1)
            more = np.stack([np.ones(SEGMENTS), p.limit[lane][i] / 8.33, p.junction[path.seg[i]], s[::POINTS] >= path.length], -1)
            out[j * SEGMENTS:(j + 1) * SEGMENTS] = np.concatenate([xy.reshape(SEGMENTS, -1), more], -1)
        return out

    def ego(self):
        """Our own state: speed, place in the lane, and how long we have stood still."""
        me, p = self.env.agent, self.planner
        s, off = p.paths[p.m.lane].locate(me.position, p.m.s[p.m.lane])
        turn = math.remainder(me.heading_theta - float(p.paths[p.m.lane].at(s)[1]), 2 * math.pi)
        return np.array([me.speed / 10, off, turn, p.m.changing, min(p.m.since_change, 6) / 6, p.m.lane == 0,
                         p.m.lane == len(p.paths) - 1, min(self.still, 10) / 10], np.float32)

    still = 0.0
