"""Build carla_city_test.ipynb: the setup cells of the check notebook plus the city test, with the planner code inside.

Run this again whenever cmdrive/planner.py or cmdrive/carla_city.py changes.
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
note = json.loads((ROOT / "carla_kaggle_check.ipynb").read_text())
setup = note["cells"][1:9]  # helpers, machine, Vulkan, download, Python client


def swap(k, old, new):
    text = "".join(setup[k]["source"])
    assert text.count(old) == 1, old
    setup[k] = setup[k] | dict(source=text.replace(old, new).splitlines(keepends=True))


# The city test can also run without graphics, so a missing GPU does not stop it.
swap(4, 'if ready("gpu", "disk", "internet"):', 'if ready("disk", "internet"):')
swap(4, """    if code:
        record("vulkan", False, "apt install failed: " + out[-300:])
    else:
""", """    record("tools", code == 0, "installed" if code == 0 else "apt install failed: " + out[-300:])
    if code == 0 and info["driver"]:
""")
swap(6, 'if ready("vulkan"):', 'if ready("tools"):')
helpers = "".join(note["cells"][10]["source"])
start, end = helpers.index("def stop(proc):"), helpers.index("def attempt(")
stop_code = helpers[start:end].rstrip() + "\n"


def cell(kind, text):
    c = dict(cell_type=kind, metadata={}, source=text.splitlines(keepends=True))
    return c | (dict(outputs=[], execution_count=None) if kind == "code" else {})


intro = """# Busy-city driving test in CARLA

Drives our planner through CARLA's downtown map with about 80 cars and 30 pedestrians, on 20 routes, half of them in night rain.

**Before you run it**, open the notebook settings and set:
1. **Accelerator:** GPU T4 x2 to get videos as well, or None to skip the GPU queue and get only the scores
2. **Internet:** On (Kaggle needs a phone-verified account for this)

Then choose **Run All**. Without a GPU, CARLA runs with its graphics off. The planner does not use the graphics.
The last cell prints the results table. Download `/kaggle/working/carla_check/city/city.json` and the two videos next to it.

The planner reads the positions of nearby cars and people from the simulator, not from the camera or LiDAR.
"""
write = "\n".join(
    f"(Path(base) / {name!r}).write_text({(ROOT / 'cmdrive' / name).read_text()!r})" for name in ("planner.py", "carla_city.py"))
run = stop_code + '''

ROUTES = 20


def city(mode, limit_s=10800):
    """Start CARLA with or without graphics, drive the routes, and return what was scored."""
    out = OUT / "city"
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)
    draw = mode == "graphics"
    env = " ".join(f"{k}={v}" for k, v in {**(vk_env if draw else {}), "OMP_PROC_BIND": "FALSE"}.items())
    flags = "-RenderOffScreen -quality-level=Low" if draw else "-nullrhi"
    server_cmd = (f"cd {CARLA} && exec runuser -u carla -- env -u DISPLAY HOME=/home/carla {env} "
                  f"stdbuf -oL -eL ./CarlaUE4.sh {flags} -nosound -carla-rpc-port=2000")
    logs, t, shown = [OUT / f"city_{who}_{mode}.log" for who in ("server", "client")], time.time(), 0
    with open(logs[0], "w") as slog, open(logs[1], "w") as clog:
        server = subprocess.Popen(["bash", "-c", server_cmd], stdout=slog, stderr=slog, start_new_session=True)
        client = subprocess.Popen([f"{VENV}/bin/python", str(Path(base) / "carla_city.py"), "--out", str(out),
                                   "--routes", str(ROUTES), "--films", "2" if draw else "0"], stdout=clog, stderr=clog, start_new_session=True)
        try:
            while client.poll() is None and server.poll() is None and time.time() - t < limit_s:
                time.sleep(10)
                lines = logs[1].read_text(errors="replace").splitlines()
                print("\\n".join(lines[shown:]), end="\\n" if lines[shown:] else "", flush=True)
                shown = len(lines)
            print(f"ended after {(time.time() - t) / 60:.1f} min, client {client.poll()}, server {server.poll()}")
            if client.poll() != 0:
                print("--- processes and open ports")
                print(sh("ps -eo pid,user,etime,time,stat,args | grep -i [c]arla | cut -c1-150; ss -ltn", 20)[1])
        finally:
            stop(client)
            stop(server)
    f = out / "city.json"
    got = json.loads(f.read_text()) if f.exists() else {"routes": []}
    if client.returncode != 0:
        for log in logs:
            print(f"--- end of {log.name}")
            print(log.read_text(errors="replace")[-3000:])
    return got | {"mode": mode}


result = {"routes": []}
if ready("tools", "download", "python_client"):
    for mode in (["graphics"] if vk_env else []) + ["no graphics"]:
        print(f"Driving with {mode}...", flush=True)
        result = city(mode)
        if result["routes"]:
            break
    record("city", len(result["routes"]) == ROUTES, f"{len(result['routes'])} of {ROUTES} routes driven with {result['mode']}")
'''
table = '''rows = result["routes"]
if not rows:
    for name, s in steps.items():
        print("PASS" if s["ok"] else "FAIL", "|", name, "|", s["note"])
else:
    from IPython.display import Markdown, Video, display
    n = len(rows)
    share = lambda k: f"{sum(r['outcome'] == k for r in rows)} of {n}"
    lines = ["| Measure | Result |", "|---|---|", f"| Map | {result['map']} ({result['mode']}) |",
             f"| Routes that could not be run | {ROUTES - n} |", f"| Arrived | {share('arrived')} |",
             f"| Crashed | {share('crash')} |", f"| Stuck or out of time | {sum(r['outcome'] in ('stuck', 'timeout') for r in rows)} of {n} |",
             f"| Left the lane | {share('left lane')} |",
             f"| Red lights run | {sum(r['red_lights_run'] for r in rows)} |",
             f"| Distance driven | {sum(r['metres'] for r in rows) / 1000:.1f} km |",
             f"| Average speed | {sum(r['speed_kmh'] for r in rows) / n:.0f} km/h |",
             f"| Distance from lane centre | {sum(r['lane_offset_m'] for r in rows) / n:.2f} m |"]
    display(Markdown("\\n".join(lines)))
    for r in rows:
        print(r["route"], r["outcome"], f"{r['metres']}/{r['of']} m", r["crash"] or "")
    for f in sorted((OUT / "city").glob("*.mp4")):
        display(Video(str(f), embed=True, width=640))
    for d in (OUT / "city").glob("frames_*"):
        shutil.rmtree(d)
'''
# The filming notebook: a few routes with graphics, on a GPU or, much slower, drawn by the CPU.
film_intro = """# Filming our planner in CARLA

Drives one or two city routes and films them from behind the car. With a GPU it films two routes in 720p.
Without one, the CPU draws the pictures: slow, small and choppy, but there is no queue.

Set **Internet** on, then choose **Run All**. The videos are in `/kaggle/working/carla_check/city/`.

The planner reads the positions of nearby cars and people from the simulator, not from the camera.
"""
film_run = run


def swap_run(old, new):
    global film_run
    assert film_run.count(old) == 1, old
    film_run = film_run.replace(old, new)


swap_run("ROUTES = 20\n", """GPU = bool(vk_env)
PICKS = [12, 9] if GPU else [12]  # 12 is a day route, 9 is in night rain
ROUTES = len(PICKS)
if not GPU:  # Mesa's software Vulkan draws on the CPU
    code, out = sh("export DEBIAN_FRONTEND=noninteractive; apt-get install -y -qq mesa-vulkan-drivers", 600)
    icd = next(iter(sorted(Path("/usr/share/vulkan/icd.d").glob("lvp_icd*.json"))), None)
    print("software Vulkan:", icd)
    if icd:
        vk_env = {"VK_ICD_FILENAMES": str(icd), "VK_DRIVER_FILES": str(icd)}
        print(sh("runuser -u carla -- env -u DISPLAY " + " ".join(f"{k}={v}" for k, v in vk_env.items()) + " vulkaninfo --summary", 60)[1][-700:])
FILM = ["--film-size", "1280", "720", "--film-fps", "10"] if GPU else ["--film-size", "640", "360", "--film-fps", "5", "--reply", "3000", "--connect", "3000"]
""")
swap_run("limit_s=10800", "limit_s=36000")
swap_run('"-RenderOffScreen -quality-level=Low"', '"-RenderOffScreen -quality-level=Low" + ("" if GPU else " -windowed -ResX=64 -ResY=64")')
swap_run('"--routes", str(ROUTES), "--films", "2" if draw else "0"]', '"--pick", *map(str, PICKS), "--films", str(ROUTES) if draw else "0", *FILM]')
swap_run('            while client.poll() is None and', '            frames = 0\n            while client.poll() is None and')
swap_run('                shown = len(lines)\n', """                shown = len(lines)
                now = len(list(out.glob("frames_*/*.jpg")))
                if now // 50 > frames // 50:
                    print(f"{now} pictures after {(time.time() - t) / 60:.0f} min", flush=True)
                frames = now
""")
swap_run('(["graphics"] if vk_env else []) + ["no graphics"]', '["graphics"] if vk_env else []')
film_cells = [cell("markdown", film_intro), *setup, cell("markdown", "## 4. The planner\n\nCopied from the project by `tools/build_carla_notebook.py`."),
              cell("code", write), cell("markdown", "## 5. Drive and film"), cell("code", film_run), cell("markdown", "## 6. Videos"), cell("code", table)]

cells = [cell("markdown", intro), *setup, cell("markdown", "## 4. The planner\n\nCopied from the project by `tools/build_carla_notebook.py`."),
         cell("code", write), cell("markdown", "## 5. Drive the city"), cell("code", run), cell("markdown", "## 6. Results"), cell("code", table)]
for name, group in (("carla_city_test", cells), ("carla_film", film_cells)):
    group = [c | dict(id=f"city-{i}") for i, c in enumerate(group)]
    out = ROOT / f"{name}.ipynb"
    out.write_text(json.dumps({**note, "cells": group}, indent=1) + "\n")
    print("wrote", out.name, len(group), "cells")
