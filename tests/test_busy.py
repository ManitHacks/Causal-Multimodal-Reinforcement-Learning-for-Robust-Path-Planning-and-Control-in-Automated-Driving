from cmdrive.eval_busy import Tally
from cmdrive.shortcut import ShortcutWorld


def test_busy_road_has_slow_cars_in_both_lanes_and_counts_overtakes():
    world = ShortcutWorld("train", traffic="busy")
    try:
        obs, _ = world.reset(options=dict(road=1000))
        tally, plain_step, done = Tally(world), world.env.step, False
        assert {car.lane.index[-1] for car in tally.cars} == {0, 1}

        def step(action):
            out = plain_step(action)
            tally.update()
            return out

        world.env.step = step
        while not done:  # take the lane with more room
            obs, _, term, trunc, info = world.step(int(obs[2] > obs[1]))
            done = term or trunc
        assert info["arrive_dest"] and not info["crash"]
        assert tally.passed > 0 and tally.changes > 0
    finally:
        world.close()


def test_weaving_traffic_mixes_speeds_and_changes_lanes_without_hitting_a_car_that_stays_put():
    world = ShortcutWorld("train", traffic="weaving")
    try:
        obs, _ = world.reset(options=dict(road=1000))
        tally, lane, done = Tally(world), round(float(obs[3])), False
        speeds = [world.env.engine.get_policy(car.id).target_speed for car in tally.cars]
        assert min(speeds) >= 6 and max(speeds) <= 18 and max(speeds) - min(speeds) > 3
        while not done:
            obs, _, term, trunc, info = world.step(lane)
            done = term or trunc
        assert tally.traffic_changes() > 0
        assert not info["crash"]
    finally:
        world.close()


def test_wide_view_reports_the_cars_around_us():
    world = ShortcutWorld("train", traffic="weaving", view="wide")
    try:
        obs, _ = world.reset(options=dict(road=1000))
        me, car = world.env.agent, world.env.engine.traffic_manager._traffic_vehicles[0]
        lane = me.lane.index[-1]
        other = me.navigation.current_ref_lanes[1 - lane]
        here = other.local_coordinates(me.position)[0]
        for shift, slot in ((6, 0), (-4, 2)):  # beside us, a little ahead and then a little behind
            car.set_position(other.position(here + shift, 0))
            car.set_velocity([1, 0], 15 / 3.6)
            car.navigation.update_localization(car)
            assert car.lane.index[-1] == 1 - lane
            seen = world._neighbours()[4 * (1 - lane):][:4]
            assert abs(seen[slot] * 50 - abs(shift)) < 0.5
            assert abs(seen[slot + 1] * 30 - 15) < 0.5
        assert world.observation_space.contains(obs)
    finally:
        world.close()
