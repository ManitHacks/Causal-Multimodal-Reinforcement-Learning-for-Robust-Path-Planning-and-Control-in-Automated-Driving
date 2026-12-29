import numpy as np
import pytest
import torch

from cmdrive.camera_causal import CLOCK, KINDS, NAMES, CameraWorld, LaneChoice, clocks, learn, load, rule


@pytest.fixture(scope="module")
def world():
    w = CameraWorld("camera_train", both=True)
    yield w
    w.close()


def go(world, plan, **options):
    seen, total = [world.reset(options=dict(road=2003, **options))[0]], 0.0
    for action in plan:
        obs, reward, *_ = world.step(action)
        seen.append(obs)
        total += reward
    return seen, total


def test_light_changes_the_picture_and_nothing_else(world):
    a, b = go(world, [1, 1, 0], blocked=0, night=False), go(world, [1, 1, 0], blocked=0, night=True)
    assert a[1] == pytest.approx(b[1], abs=1e-3)
    for x, y in zip(a[0], b[0]):
        assert np.abs(x[0][0].astype(int) - x[0][1]).mean() > 30  # day and night look different
        assert np.abs(x[0][0].astype(int) - y[0][0]).mean() < 0.5  # the same drive looks the same
        assert np.allclose(x[1], y[1], atol=0.05) and np.allclose(x[2], y[2], atol=0.05)  # the physics repeats to a few cm


def test_lost_lidar_leaves_the_camera(world):
    world.lidar_dropout = 1.0
    (image, cloud, _, _), _ = world.reset(options=dict(road=2003, blocked=0, night=False))
    world.lidar_dropout = 0.5
    assert cloud[..., 2].sum() == 0 and image[0].std() > 10


def test_the_clock_is_the_same_on_the_road_and_in_the_recordings(world):
    seen, _ = go(world, [1, 1], blocked=0, night=False)
    assert [s[3][CLOCK] for s in seen] == pytest.approx(clocks(np.array([False, False, True])))
    assert clocks(np.array([False, True, False, False])) == pytest.approx([0, 0.05, 0, 0.05])


def test_the_rule_moves_away_from_a_car_ahead(world):
    lanes = world.reset(options=dict(road=2003, blocked=0, night=False))[0][2]
    cloud = np.zeros((3, 240, 3), np.float32)
    assert rule(cloud, lanes, None) is None
    world.body.m.lane = 0
    lanes = world.sensors.map()
    cloud[0, :3] = [[20, 0, 1], [20, 0.5, 1], [20, -0.5, 1]]  # straight ahead
    assert rule(cloud, lanes, None) == 1


def fake_drives(folder, n=800):
    """One-choice drives. Reward comes from taking the lane without the bright patch; the light matches it in training."""
    rng = np.random.default_rng(0)
    blocked = rng.integers(0, 2, n)
    day = np.full((n, 54, 96, 3), 150, np.uint8)
    seen = rng.random(n) < 0.7  # the patch is not always there, so the light is tempting
    for i in np.nonzero(seen)[0]:
        day[i, 20:40, 10 + 50 * blocked[i]:36 + 50 * blocked[i]] = 255
    action = rng.integers(0, 2, n)
    data = dict(day=day, night=(day * 0.4).astype(np.uint8), lidar=np.zeros((n, 3, 240, 3)), map=np.zeros((n, 18, 12)), ego=np.zeros((n, 8)),
                action=action, reward=np.where(action == blocked, 0.0, 100.0), done=np.ones(n), blocked=blocked, drive=np.arange(n))
    for name, kind in zip(NAMES, KINDS):
        np.save(folder / f"{name}.npy", data[name].astype(kind))


def test_causal_learning_ignores_the_light(tmp_path):
    fake_drives(tmp_path)
    right = {}
    d = {n: np.load(tmp_path / f"{n}.npy") for n in NAMES}
    rows = np.nonzero((d["day"] == 255).any((1, 2, 3)))[0][:200]  # the real clue is there, and the light is flipped
    flipped = np.where((d["blocked"][rows] == 0)[:, None, None, None], d["day"][rows], d["night"][rows])
    for method in ("plain", "causal"):
        learn(tmp_path, tmp_path / f"{method}.pt", method, steps=100, batch=32, start=None, device="cpu", lr=1e-3)
        model = load(tmp_path / f"{method}.pt")
        with torch.no_grad():
            see = [torch.from_numpy(x) for x in (flipped, d["lidar"][rows].astype(np.float32), d["map"][rows], d["ego"][rows])]
            right[method] = float(((model(*see)[1] > 0).numpy() == (d["blocked"][rows] == 0)).mean())
    assert right["causal"] > 0.9
    assert right["causal"] > right["plain"] + 0.2


def test_every_sensor_set_answers():
    for sensors in (("camera", "lidar"), ("lidar",), ("camera",), ()):
        value, lead = LaneChoice(sensors, level=True)(torch.zeros(2, 54, 96, 3, dtype=torch.uint8), torch.zeros(2, 3, 240, 3), torch.zeros(2, 18, 12), torch.zeros(2, 8))
        assert value.shape == lead.shape == (2,)


def test_own_speed_is_hidden_unless_asked_for():
    seen = [torch.zeros(1, 54, 96, 3, dtype=torch.uint8), torch.zeros(1, 3, 240, 3), torch.zeros(1, 18, 12)]
    slow, fast = torch.zeros(1, 8), torch.zeros(1, 8)
    fast[0, 0] = 0.8
    for speed in (False, True):
        model = LaneChoice(speed=speed).eval()
        with torch.no_grad():
            assert torch.equal(model(*seen, slow)[1], model(*seen, fast)[1]) != speed
    assert fast[0, 0] == pytest.approx(0.8)  # the caller's numbers stay as they were
