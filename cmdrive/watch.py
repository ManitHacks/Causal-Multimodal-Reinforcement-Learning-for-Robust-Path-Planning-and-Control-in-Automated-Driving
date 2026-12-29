"""Watch a trained shortcut-test policy drive live in MetaDrive's own 3D window."""
import argparse
import time
from pathlib import Path

from cmdrive.eval_busy import RULES, Tally, choose, view_for
from cmdrive.shortcut import ShortcutWorld

LANE = ("left", "right")


def set_light(engine, night, level=None):
    """Match the picture to the brightness clue. PPO gets only a number, so this changes nothing it sees."""
    level = level or (0.2 if night else 1.0)
    engine.world_light.direction_np.node().setColor((level, level, level, 1))
    engine.world_light.ambient_np.node().setColor((0.25 * level, 0.25 * level, 0.3 * level, 1))
    sky = engine.sky_box.origin
    if night:  # paint the sky one dark colour, over its own picture
        sky.setShaderOff(100)
        sky.setTextureOff(100)
        sky.setLightOff(100)
        sky.setColor((0.02, 0.03, 0.07, 1), 100)
    else:
        sky.clearShader()
        sky.clearTexture()
        sky.clearLight()
        sky.clearColor()


def make_board(engine):
    from direct.gui.OnscreenText import OnscreenText
    from panda3d.core import TextNode
    return OnscreenText("", parent=engine.a2dTopLeft, pos=(0.05, -0.1), scale=0.065, align=TextNode.ALeft,
                        fg=(1, 1, 1, 1), bg=(0, 0, 0, 0.6), mayChange=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", nargs="?", help="a trained .zip, or a rule such as 'careful'; "
                   "default: the shortcut policy, or the control policy with --busy")
    p.add_argument("--busy", action="store_true", help="slow cars in both lanes, by day, seen from higher up")
    p.add_argument("--weaving", action="store_true", help="like --busy, with mixed speeds and cars that change lanes")
    p.add_argument("--roads", type=int, nargs="+", default=[11, 8], help="test roads, 0-99")
    p.add_argument("--light", choices=("both", "normal", "flipped"), default="both")
    p.add_argument("--lidar-dropout", type=float, default=0.0, help="share of decisions without LiDAR gaps")
    p.add_argument("--fast", action="store_true", help="do not hold the drive to real time")
    p.add_argument("--shots", type=Path, help="save a picture every 5 s of driving into this folder")
    a = p.parse_args()
    a.busy = a.busy or a.weaving
    a.model = a.model or f"models/phase2_{'control' if a.busy else 'shortcut'}_s0.zip"

    from cmdrive.eval_shortcut import load
    model = a.model if a.model in RULES else load(a.model)
    world = ShortcutWorld(
        "test", view=view_for(model), lidar_dropout=a.lidar_dropout, use_render=True, window_size=(1200, 800),
        show_logo=False, interface_panel=["dashboard"], traffic="weaving" if a.weaving else "busy" if a.busy else "one_lane",
        **(dict(camera_dist=13, camera_height=6.5, show_interface_navi_mark=False) if a.busy else {}),
    )
    env = world.env
    plain_step = env.step
    now, tally, board = {}, None, None

    def step(action):
        out = plain_step(action)
        if not a.fast:  # one step is 0.1 s of driving
            time.sleep(max(0.0, now["due"] - time.perf_counter()))
            now["due"] = max(now["due"], time.perf_counter() - 0.1) + 0.1
        inside = env.agent.lane.index[-1]
        if a.busy:
            tally.update()
            board.setText(f"Road {world.road}   {(world.steps + 1) / 10:.0f} s   {env.agent.speed_km_h:.0f} km/h\n"
                          f"{'Rule' if a.model in RULES else 'PPO'} wants: {LANE[now['choice']]} lane\n"
                          f"Cars overtaken: {tally.passed}\nLane changes: {tally.changes}\n"
                          f"Collisions: {int(out[4]['crash'])}")
        else:
            env.render(text={
                "Road": f"{world.road}, {now['light']} light",
                "Light": f"{'night' if world.night else 'day'} (in training: {LANE[not world.night]} lane blocked)",
                "LiDAR for this choice": "lost" if now["blind"] else "working",
                "Really blocked": f"{LANE[world.blocked]} lane",
                "PPO wants": f"{LANE[now['choice']]} lane",
                "Car is in": f"{LANE[inside]} lane" + (" (blocked)" if inside == world.blocked else ""),
            })
        if a.shots and world.steps % 50 == 49:
            env.engine.win.saveScreenshot(str(a.shots / f"{world.road}_{now['light']}_{world.steps + 1}.png"))
        return out

    env.step = step
    if a.shots:
        a.shots.mkdir(parents=True, exist_ok=True)
    try:
        for road in a.roads:
            for light in ("day",) if a.busy else ("normal", "flipped") if a.light == "both" else (a.light,):
                if a.weaving:  # same light as in eval_busy, so the drive matches the scored one
                    world.correlation = 0.5
                    obs, _ = world.reset(seed=road, options=dict(road=road))
                    light = "night" if world.night else "day"
                else:
                    obs, _ = world.reset(options=dict(road=road, aligned=light == "normal"))
                if a.busy:
                    if world.night and not a.weaving:  # always drive by day here
                        world.night, world.brightness = False, 1 - world.brightness
                        obs[0] = world.brightness
                    tally = Tally(world)
                    board = board or make_board(env.engine)
                now["light"] = light
                set_light(env.engine, world.night)
                began = time.perf_counter()
                now["due"] = time.perf_counter() + 0.1
                done = False
                while not done:
                    now["blind"] = world.blind
                    now["choice"] = choose(model, obs)
                    obs, _, term, trunc, info = world.step(now["choice"])
                    done = term or trunc
                end = "reached the end" if info["arrive_dest"] else "did not finish"
                print(f"road {road}, {light} light: {end} in {world.steps / 10} s "
                      f"(took {time.perf_counter() - began:.0f} s to show), " + (
                          f"{tally.passed} cars overtaken, {tally.changes} lane changes, crash: {info['crash']}" if a.busy
                          else f"{info['blocked_share']:.0%} of the drive in the blocked lane"), flush=True)
    finally:
        world.close()


if __name__ == "__main__":
    main()
