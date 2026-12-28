import numpy as np

from cmdrive.shortcut import ShortcutWorld


def test_dropouts_hide_the_gaps_at_the_set_rate_and_repeat_for_a_chosen_road():
    world = ShortcutWorld("test", lidar_dropout=0.5)

    def record(aligned):
        obs, _ = world.reset(options=dict(road=5, aligned=aligned))
        seen, blind = [obs], [world.blind]
        for _ in range(6):
            seen.append(world.step(world.blocked)[0])
            blind.append(world.blind)
        return np.array(seen), blind

    try:
        (a, blind_a), (b, blind_b) = record(True), record(False)
        assert blind_a == blind_b and 0 < sum(blind_a) < len(blind_a)
        assert (a[blind_a][:, 1:3] == 1).all()
        assert a[~np.array(blind_a)][:, 1:3].min() < 1  # in the blocked lane LiDAR does show a car
        np.testing.assert_allclose(a[:, 1:], b[:, 1:], atol=2e-3)
        shares = []
        for _ in range(400):
            world._see()
            shares.append(world.blind)
        assert 0.4 < np.mean(shares) < 0.6
    finally:
        world.close()


def test_running_out_of_time_ends_the_drive_for_good():
    world = ShortcutWorld("train")
    try:
        world.reset(options=dict(road=1000))
        done = False
        while not done:  # stay behind the slow cars until time runs out
            _, _, term, trunc, info = world.step(world.blocked)
            done = term or trunc
        assert info["max_step"] and not info["arrive_dest"]
        assert term  # PPO adds an imagined future reward to drives that are only truncated
    finally:
        world.close()
