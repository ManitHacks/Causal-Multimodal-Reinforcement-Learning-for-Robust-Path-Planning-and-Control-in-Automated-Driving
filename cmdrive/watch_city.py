"""Watch the planner (or PPO choosing for it) drive through traffic live in MetaDrive's 3D window."""
import argparse
import time
from pathlib import Path

from cmdrive.eval_city import SCENARIOS, clear_start, make_driver, scenario
from cmdrive.watch import make_board


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("driver", nargs="?", default="planner", help="'planner', 'pure_pursuit' or a trained .zip")
    p.add_argument("--scenario", choices=SCENARIOS, default="heavy")
    p.add_argument("--roads", type=int, nargs="+", default=[0, 1], help="test roads, 0-99")
    p.add_argument("--max-kmh", type=float, default=30)
    p.add_argument("--fast", action="store_true", help="do not hold the drive to real time")
    p.add_argument("--shots", type=Path, help="save a picture every 5 s of driving into this folder")
    a = p.parse_args()
    env = scenario(a.scenario, "test", use_render=True, window_size=(1200, 800), show_logo=False,
                   interface_panel=["dashboard"], camera_dist=13, camera_height=6.5)
    reset, act, *planner = make_driver(a.driver, env, a.max_kmh)
    if a.shots:
        a.shots.mkdir(parents=True, exist_ok=True)
    board, still = None, 0
    try:
        for road in a.roads:
            obs, _ = env.reset(seed=road)
            clear_start(env)
            reset()
            board, done, n, still, due = board or make_board(env.engine), False, 0, 0, time.perf_counter()
            while not done:
                obs, _, term, trunc, info = env.step(act(obs))
                n += 1
                still = still + 1 if env.agent.speed < 0.5 else 0
                done = term or trunc or still > 600
                why = planner[0].why.get(planner[0].m.lane, "") if planner else ""
                why = {"leader": "following", "junction": "waiting for a gap", "predicted": "avoiding a predicted conflict",
                       "nothing clear": "emergency", "curve": "free road"}.get(why, why)
                board.setText(f"Road {road}, {a.scenario} traffic   {n / 10:.0f} s\n{env.agent.speed_km_h:.0f} km/h   {why}\n"
                              f"Collision: {'YES' if info['crash'] else 'no'}")
                if not a.fast:
                    due = max(due + 0.1, time.perf_counter() - 0.1)
                    time.sleep(max(0.0, due - time.perf_counter()))
                if a.shots and n % 50 == 0:
                    env.engine.win.saveScreenshot(str(a.shots / f"city_{road}_{n}.png"))
            end = "arrived" if info["arrive_dest"] else "crashed" if info["crash"] else "left the road" if info["out_of_road"] else "stuck in a jam"
            print(f"road {road}: {end} after {n / 10:.0f} s", flush=True)
    finally:
        env.close()


if __name__ == "__main__":
    main()
