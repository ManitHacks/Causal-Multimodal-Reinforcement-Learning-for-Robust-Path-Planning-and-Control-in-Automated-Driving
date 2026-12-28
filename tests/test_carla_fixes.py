"""The three faults seen in the first CARLA run, replayed in the stand-in city or against simple physics."""
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
START = """
import random, numpy as np, carla
from cmdrive.carla_city import *
w = carla.W
start = w.get_map().get_waypoint(carla.Location(20, 0)).transform
ego = w.spawn_actor(w.get_blueprint_library().find("vehicle.x"), start)
p = CityPlanner(w, ego, make_route(w.get_map(), start, 80, random.Random(0)), Params())
p.reset()
def drive(steps):
    for _ in range(steps):
        ego.apply_control(p.control())
        w.tick()
    return p.m.s[0]
"""


def stand_in(code, src=ROOT):
    env = os.environ | {"PYTHONPATH": f"{ROOT / 'tests' / 'stand_in'}:{src}"}
    done = subprocess.run([sys.executable, "-c", START + code], env=env, capture_output=True, text=True, timeout=100, cwd=src)
    assert done.returncode == 0, done.stderr[-1500:]
    return done.stdout.split()


def test_expects_cars_to_stop_at_their_red_light():
    code = """
w.f = 0  # red
other = w.spawn_actor(w.get_blueprint_library().find("vehicle.y"), w.get_map().get_waypoint(carla.Location(28, 0)).transform)
t = p.things()[0]
far = max(np.hypot(*(xy[-1] - t.xy)) for xy, h in p.predict(t))
w.f = 300  # green
t = p.things()[0]
print(far, max(np.hypot(*(xy[-1] - t.xy)) for xy, h in p.predict(t)))
"""
    red, green = map(float, stand_in(code))
    assert red < 25 < 40 < green  # the crossing starts 24 m ahead of its centre


def test_does_not_freeze_for_a_stopped_car_behind_at_an_angle():
    code = """
w.f = 260
behind = lambda: [Thing(np.array([12.0, -2.0]), 0.5, 0.0, 4.5, 2.0, Lane(w.get_map().get_waypoint(carla.Location(12, 0))))]
p.things = behind
print(drive(100))
"""
    assert float(stand_in(code)[0]) > 20


def test_keeps_braking_once_it_decided_to_stop_for_yellow():
    code = """
w.f = 470  # yellow until 500, then red
p.lights = {int(i): [carla.Light()] for i in p.lights} or {20: [carla.Light()]}
i = next(iter(p.lights))
p.agent = type("A", (), dict(speed=2.0, LENGTH=4.8))()
p.m.s = [p.paths[0].s[i] - 2.4 - 1.8]
first = p.red_light(0, i)
p.m.s = [p.paths[0].s[i] - 2.4 - 1.4]  # a little too close to call it again
print(first, p.red_light(0, i))
w.f = 300  # green
print(p.red_light(0, i))
"""
    assert stand_in(code) == ["True", "True", "False"]


@pytest.mark.parametrize("push, grip", [(4.0, 8.0), (9.0, 40.0), (12.0, 80.0)])
def test_pedals_learn_the_car_and_brake_gently(push, grip):
    sys.path.insert(0, str(ROOT / "tests" / "stand_in"))
    from cmdrive.carla_city import Pedals
    pedals, v, got, worst = Pedals(), 0.0, 0.0, []
    for lap in range(6):
        for step in range(150):
            want = 1.0 if v < 7 and step < 70 else -1.2
            throttle, brake = pedals(want, v, got)
            new = max(0.0, v + 0.1 * (push * throttle - grip * brake - (0.3 if v > 0 else 0)))
            got, v = (new - v) / 0.1, new
            if lap >= 3:
                worst.append(-got)
    assert max(worst) < 2.0
    assert v == 0
