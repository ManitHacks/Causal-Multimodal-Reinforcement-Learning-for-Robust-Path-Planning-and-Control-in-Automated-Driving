"""The fusion model: input handling, and that the driver never looks at the simulator's list of cars."""
import torch

from cmdrive.eval_city import clear_start
from cmdrive.fusion import ACCELS, BEHIND, CELL, FINE, FINE_CELL, GRID, Driver, Fusion, choose, soft
from cmdrive.sensors import EGO, LANES, MAP_FEATURES, PAST, POINTS, REACH, SEGMENTS, SPACING, camera_world


def sample(b=2):
    lanes = torch.randn(b, LANES * SEGMENTS, MAP_FEATURES)
    lanes[..., -4] = 1
    return torch.randint(0, 255, (b, 54, 96, 3), dtype=torch.uint8), torch.randn(b, len(PAST), 240, 3) * 20, lanes, torch.randn(b, EGO)


def test_grid_puts_points_in_the_right_cell():
    points = torch.zeros(1, len(PAST), 240, 3)
    points[0, 0, 0] = torch.tensor([10.0, -4.0, 1.0])
    points[0, 0, 1] = torch.tensor([10.0, 4.0, 0.0])  # no hit
    points[0, 0, 2] = torch.tensor([60.0, 0.0, 1.0])  # outside
    cells = Fusion.grid(points)
    assert cells.sum() == 1
    assert cells[0, 0, int(10 / CELL + GRID / 2), int(-4 / CELL + GRID / 2)] == 1


def test_path_is_drawn_where_we_would_drive():
    points = torch.zeros(1, len(PAST), 240, 3)
    points[0, 0, 0] = torch.tensor([20.0, 0.5, 1.0])  # a car in our lane
    lanes = torch.zeros(1, LANES * SEGMENTS, MAP_FEATURES)
    mine = torch.zeros(SEGMENTS * POINTS, 2)
    mine[:, 0] = torch.arange(SEGMENTS * POINTS) * SPACING / REACH  # straight ahead
    lanes[0, SEGMENTS:2 * SEGMENTS, :2 * POINTS] = mine.reshape(SEGMENTS, -1)
    lanes[0, SEGMENTS:2 * SEGMENTS, -4] = 1
    view = Fusion.view(points, lanes)[0]
    cell = lambda x, y: (int((x + BEHIND) / FINE_CELL), int(y / FINE_CELL + FINE / 2))
    hits, left, ours, right = view[0], *view[len(PAST):]
    assert hits.sum() == 1 and hits[cell(20, 0.5)] == 1
    assert ours[cell(20, 0.5)] > 0 and ours[cell(20, 3.5)] == 0 and ours[cell(-5, 0)] == 0
    assert ours[cell(5, 0)] > ours[cell(40, 0)] > 0
    assert left.sum() == 0 and right.sum() == 0  # lanes that do not exist are not drawn


def test_soft_target_keeps_the_acceleration():
    a = torch.tensor([-8.0, -3.1, 0.3, 1.5, 9.0])
    assert torch.allclose(soft(a) @ torch.tensor(ACCELS), a.clamp(-8, 1.5), atol=1e-5)


def test_careful_brakes_harder_only_when_braking_is_an_option():
    unsure, sure = torch.zeros(len(ACCELS)), torch.zeros(len(ACCELS))
    unsure[0], unsure[6], sure[6] = 0.3, 0.7, 1.0
    assert choose(unsure, 3.0) < choose(unsure) < 0
    assert choose(sure, 3.0) == choose(sure) == float(torch.tensor(ACCELS[6]))


def test_a_missing_sensor_changes_nothing_it_would_have_said():
    model = Fusion().eval()
    image, points, lanes, ego = sample()
    off = torch.tensor([[True, False]] * 2)
    with torch.inference_mode():
        a = model(image, points, lanes, ego, off)[0]
        b = model(255 - image, points, lanes, ego, off)[0]
        c = model(255 - image, points, lanes, ego)[0]
    assert torch.allclose(a, b, atol=1e-5) and not torch.allclose(a, c, atol=1e-5)


def test_drives_without_asking_where_cars_are():
    env = camera_world("light", "train")
    try:
        env.reset(seed=1000)
        clear_start(env)
        driver = Driver(env, Fusion().eval())
        driver.reset()

        def peek():
            raise AssertionError("looked at the simulator's cars")
        driver.body.things = peek
        for _ in range(20):
            env.step(driver.act())
        assert driver.teacher is None
    finally:
        env.close()
