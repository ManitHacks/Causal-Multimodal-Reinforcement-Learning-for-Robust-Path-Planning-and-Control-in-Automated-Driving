"""Build carla_city_test.ipynb: the setup cells of the check notebook plus the city test, with the planner code inside.

Run this again whenever cmdrive/planner.py or a cmdrive/carla_*.py file changes, or one of the files listed in FILES.
"""
import hashlib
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

# The lighting test for the camera + LiDAR model: everything on a GPU, or a short rehearsal of every step on a CPU.
causal_intro = """# The causal camera + LiDAR model in CARLA

Slow cars fill one of two lanes on a motorway. In practice, night always means the left lane is blocked. The test flips only the light.

1. Drive with the models trained in MetaDrive, as they are
2. Record practice drives in CARLA, with every moment drawn by day and by night
3. Let the causal and the plain model practise on them
4. Drive both on roads they have not seen, in normal and in flipped light, and film the first one

Set **Internet** on. With a **GPU T4 x2** it does everything. Without a GPU it only rehearses each step for a few seconds.
"""
FILES = ("__init__", "planner", "carla_city", "envs", "pure_pursuit", "sensors", "fusion", "lane_choice", "carla_causal")
MODELS = tuple(f"camera_{kind}_s{seed}.pt" for seed in range(3) for kind in ("causal", "plain"))
COMMIT = "3f7a4fd"
SUMS = {name: hashlib.sha256((ROOT / "models" / name).read_bytes()).hexdigest() for name in MODELS}
causal_write = "\n".join([
    'CODE = Path(base) / "code"', '(CODE / "cmdrive").mkdir(parents=True, exist_ok=True)',
    *(f"(CODE / 'cmdrive' / '{n}.py').write_text({(ROOT / 'cmdrive' / f'{n}.py').read_text()!r})" for n in FILES),
    "import hashlib, urllib.request", '(CODE / "models").mkdir(exist_ok=True)',
    f"for name, want in {SUMS!r}.items():",
    f'    got = urllib.request.urlopen("https://raw.githubusercontent.com/ManitHacks/Causal-Multimodal-Reinforcement-Learning-for-Robust-Path-Planning-and-Control-in-Automated-Driving/{COMMIT}/models/" + name).read()',
    "    assert hashlib.sha256(got).hexdigest() == want, name", '    (CODE / "models" / name).write_bytes(got)',
    'code, out = sh(f"uv pip install -q --python {VENV}/bin/python torch --index-url https://download.pytorch.org/whl/cpu && "',
    '               f"uv pip install -q --python {VENV}/bin/python gymnasium pillow numpy && cd {CODE} && {VENV}/bin/python -c \'import cmdrive.carla_causal\'", 1200)',
    'record("model_code", code == 0, "ready" if code == 0 else out[-1500:])', ""])
lavapipe = """GPU = bool(vk_env)
if not GPU:  # Mesa's software Vulkan draws on the CPU
    sh("export DEBIAN_FRONTEND=noninteractive; apt-get install -y -qq mesa-vulkan-drivers", 600)
    icd = next(iter(sorted(Path("/usr/share/vulkan/icd.d").glob("lvp_icd*.json"))), None)
    print("software Vulkan:", icd)
    vk_env = {"VK_ICD_FILENAMES": str(icd), "VK_DRIVER_FILES": str(icd)}
"""
helpers = lavapipe + stop_code + '''

RUN, server, drawing, faults = OUT / "causal", None, None, []
RUN.mkdir(exist_ok=True)
T0 = time.time()


def start_server(draw, town=None):
    """CARLA, already in the town the next step needs: loading another one later made it crash while drawing."""
    town = town or ("Town04" if GPU or not draw else "Town10HD_Opt")
    global server, drawing
    if server and server.poll() is None:
        if (draw, town) == drawing:
            return
        stop(server)
    drawing = draw, town
    env = " ".join(f"{k}={v}" for k, v in {**vk_env, "OMP_PROC_BIND": "FALSE"}.items())
    small = "" if GPU else " -windowed -ResX=64 -ResY=64"
    cmd = (f"cd {CARLA} && exec runuser -u carla -- env -u DISPLAY HOME=/home/carla {env} stdbuf -oL -eL "
           f"./CarlaUE4.sh {'-RenderOffScreen -quality-level=Low' + small if draw else '-nullrhi'} -nosound -carla-rpc-port=2000")
    ini = CARLA / "CarlaUE4/Config/DefaultEngine.ini"  # the map CARLA opens with
    if ini.exists():
        text, n = re.subn(r"(?m)^(GameDefaultMap|ServerDefaultMap)=.*$", lambda m: f"{m[1]}=/Game/Carla/Maps/{town}.{town}", ini.read_text())
        ini.write_text(text)
        print(f"first map set to {town} in {n} places", flush=True)
    log = open(OUT / f"server_{int(time.time() - T0)}.log", "w")
    server = subprocess.Popen(["bash", "-c", cmd], stdout=log, stderr=log, start_new_session=True)


def go(name, cmd, limit_min, tries=1, town=None):
    """Run one step, show what it prints, and carry on with the next step even if it fails."""
    for k in range(tries):
        if "-m cmdrive.carla_causal" in cmd:
            start_server("--no-camera" not in cmd and " roads " not in cmd, town)
        print(f"\\n=== {name}, {(time.time() - T0) / 60:.0f} min after the start", flush=True)
        t, shown, log = time.time(), 0, OUT / f"step_{name}.log"
        with open(log, "w") as f:
            again = " --resume" if k and "-m cmdrive.carla_causal" in cmd else ""
            p = subprocess.Popen(["bash", "-c", f"cd {CODE} && exec {cmd}{again}"], stdout=f, stderr=f, start_new_session=True)
            while p.poll() is None and time.time() - t < limit_min * 60:
                time.sleep(3)
                lines = log.read_text(errors="replace").splitlines()
                print("\\n".join(lines[shown:]), end="\\n" if lines[shown:] else "", flush=True)
                shown = len(lines)
        ok = p.poll() == 0
        if p.poll() is None:
            stop(p)
        print("\\n".join(log.read_text(errors="replace").splitlines()[shown:]))
        if not ok:
            print("--- end of the server's log:", max(OUT.glob("server_*.log"), key=os.path.getmtime).read_text(errors="replace")[-1500:] if server else "")
        print(f"{name}: {'done' if ok else 'FAILED'} in {(time.time() - t) / 60:.1f} min, server {'running' if server and server.poll() is None else 'not running'}", flush=True)
        if ok:
            return True
        if server and "-m cmdrive.carla_causal" in cmd:
            stop(server)
    faults.append(name)
    return False


PY, W = f"{VENV}/bin/python -u -m cmdrive.carla_causal", f"--out {RUN} --reply {300 if GPU else 1200} --patience {90 if GPU else 1200}" + (" --keep-drawing" if GPU else "")
KINDS = ("causal", "plain")
'''
causal_run = helpers + '''

def learn(seed, how):
    return all([go(f"learn_{m}_s{seed}", f"{sys.executable} -u -m cmdrive.lane_choice {m} --data {RUN}/drives --start models/camera_{m}_s{seed}.pt "
                                         f"--out {RUN}/carla_{m}_s{seed}.pt --seed {seed} {how}", 60) for m in KINDS])


if ready("download", "python_client", "model_code"):
    old = lambda s: " ".join(f"models/camera_{m}_s{s}.pt" for m in KINDS)
    new = lambda s: " ".join(f"{RUN}/carla_{m}_s{s}.pt" for m in KINDS)
    if go("roads", f"{PY} roads {W}", 60, 2) and GPU:
        for extra in ("", " --opt"):  # if the usual map of the test town does not work, use the one built in layers
            home, away = (json.loads((RUN / "roads.json").read_text())[f"{k}_town"] + extra.replace(" --opt", "_Opt") for k in ("train", "test"))
            if go("screen" + extra.replace(" --", "_"), f"{PY} screen {W}{extra}", 40, 40, away):
                break
        W += extra
        go("lights", f"{PY} lights {W} --settle 4 --label test_town", 20, 2, away)
        go("lights_practice_town", f"{PY} lights {W} --settle 4 --label practice_town --practice-town", 20, 2, home)
        go("before_s0", f"{PY} test {old(0)} {W}", 60, 12, away)
        if go("record", f"{PY} record {W} --drives 800 --minutes 200", 240, 20, home):
            if learn(0, "--steps 3000 --mirror --lr 1e-4"):
                filmed = 0
                for k in range(6):  # two roads, the first ones on which CARLA does not crash
                    filmed += filmed < 2 and go(f"film_road{k}", f"{PY} film {new(0)} {W} --film-roads {k}", 30, 2, away)
                go("after_s0", f"{PY} test {new(0)} {W}", 60, 12, away)
            for seed in (1, 2):  # the other two copies of each model, trained from scratch with another seed
                go(f"before_s{seed}", f"{PY} test {old(seed)} {W}", 60, 12, away)
                if learn(seed, "--steps 3000 --mirror --lr 1e-4"):
                    go(f"after_s{seed}", f"{PY} test {new(seed)} {W}", 60, 12, away)
    elif "roads" not in faults:  # a rehearsal: whole drives with graphics off, then a few moments with real pictures
        go("drives_no_pictures", f"{PY} test models/camera_causal_s0.pt {W} --roads 3 --no-camera", 60)
        go("record_no_pictures", f"{PY} record {W} --drives 6 --no-camera", 60)
        size = "--moments 2 --settle 3 --bare"
        go("before", f"{PY} test models/camera_causal_s0.pt {W} {size} --roads 1", 90, 2)
        if go("record", f"{PY} record {W} {size} --drives 2", 90, 2) and learn(0, "--steps 5 --batch 4"):
            go("film", f"{PY} film {RUN}/carla_causal_s0.pt {W} {size} --film-size 320 180", 90, 2)
    stop(server)
    record("causal", not faults, "all steps done" if not faults else "failed: " + ", ".join(faults))
'''
causal_table = '''from IPython.display import Image, Video, display
tests = {f: json.loads(f.read_text())["episodes"] for f in sorted(RUN.glob("test_*.json"))}
shared = set.intersection(*[{x["road"] for x in r if x["aligned"]} & {x["road"] for x in r if not x["aligned"]} for r in tests.values()]) if tests else set()
print(len(shared), "roads finished by every model")
for f, r in tests.items():
    r = [x for x in r if x["road"] in shared]
    for light in (True, False):
        e = [x for x in r if x["aligned"] == light]
        print(f.stem, "normal " if light else "flipped", {k: f"{sum(x[k] for x in e)} of {len(e)}" for k in ("arrive_dest", "crash", "out_of_road", "max_step")})
for f in sorted(RUN.glob("*.png")):
    print(f.name)
    display(Image(str(f), width=600))
for f in sorted(RUN.glob("*.mp4")):
    print(f.name)
    display(Video(str(f), embed=True, width=640))
for d in RUN.glob("road*_*"):
    if d.is_dir():
        shutil.rmtree(d)
print(sh(f"du -sh {RUN}/*", 30)[1])
'''
causal_cells = [cell("markdown", causal_intro), *setup, cell("markdown", "## 4. The model\n\nCopied from the project by `tools/build_carla_notebook.py`; the trained models come from its public repository."),
                cell("code", causal_write), cell("markdown", "## 5. Drive, practise, drive again"), cell("code", "import sys\n" + causal_run), cell("markdown", "## 6. Results"), cell("code", causal_table)]

traffic_intro = """# The causal camera + LiDAR model in two-lane traffic

Slow cars in both lanes of a motorway, each in a random one. The models practised in CARLA with slow cars in one lane only, and are not
trained any further here. They come from the output of the `carla_causal` run, which has to be attached as an input.

Set **Internet** on and use a **GPU T4 x2**.
"""
traffic_run = helpers + '''
found = sorted(Path("/kaggle/input").rglob("carla_causal_s0.pt"))
record("carla_models", bool(found), str(found[:1]))
if ready("download", "python_client", "model_code", "carla_models") and GPU:
    for f in found[0].parent.glob("carla_*_s?.pt"):
        shutil.copy(f, RUN)
    away = json.loads((found[0].parent / "roads.json").read_text())["test_town"]
    for name in ("clear", "fog"):  # the same roads as in the lighting test, without those on which CARLA crashed
        (RUN / name).mkdir(exist_ok=True)
        for f in ("roads.json", "crashes.json"):
            if (found[0].parent / f).exists():
                shutil.copy(found[0].parent / f, RUN / name)
    all_of = lambda kind: " ".join(f"{RUN}/carla_{kind}_s{s}.pt" for s in range(3))
    # clear: LiDAR always works. fog: it gives the model nothing on half of the decisions, as in the lighting test
    how = {name: W.replace(f"--out {RUN} ", f"--out {RUN}/{name} ") + f" --traffic both --lidar-dropout {share}" for name, share in (("clear", 0), ("fog", 0.5))}
    two = f"{RUN}/carla_causal_s0.pt {RUN}/carla_causal_s1.pt"
    go("film_clear", f"{PY} film {two} {how['clear']} --film-roads 0 1", 40, 6, away)
    go("film_fog", f"{PY} film {RUN}/carla_causal_s0.pt {how['fog']} --film-roads 0 1", 40, 6, away)
    go("rule_clear", f"{PY} test rule {how['clear']}", 40, 12, away)
    go("causal_clear", f"{PY} test {all_of('causal')} {how['clear']}", 60, 12, away)
    go("causal_fog", f"{PY} test {all_of('causal')} {how['fog']}", 60, 12, away)
    go("plain_clear", f"{PY} test {all_of('plain')} {how['clear']}", 60, 12, away)
    stop(server)
    record("traffic", not faults, "all steps done" if not faults else "failed: " + ", ".join(faults))
'''
traffic_table = '''from IPython.display import Video, display
for f in sorted(RUN.glob("*/test_*.json")):
    r = json.loads(f.read_text())["episodes"]
    print(f.parent.name, f.stem, {k: f"{sum(x[k] for x in r)} of {len(r)}" for k in ("arrive_dest", "crash", "out_of_road", "max_step")},
          "cars passed per drive", round(sum(x["passed"] for x in r) / max(len(r), 1), 1))
for f in sorted(RUN.glob("*/*.mp4")):
    print(f.parent.name, f.name)
    display(Video(str(f), embed=True, width=640))
for d in RUN.glob("*/road*_*"):
    if d.is_dir():
        shutil.rmtree(d)
print(sh(f"du -sh {RUN}/*", 30)[1])
'''
traffic_cells = [cell("markdown", traffic_intro), *setup, cell("markdown", "## 4. The model\n\nCopied from the project by `tools/build_carla_notebook.py`."), cell("code", causal_write),
                 cell("markdown", "## 5. Drive"), cell("code", "import sys\n" + traffic_run), cell("markdown", "## 6. Results"), cell("code", traffic_table)]

cells = [cell("markdown", intro), *setup, cell("markdown", "## 4. The planner\n\nCopied from the project by `tools/build_carla_notebook.py`."),
         cell("code", write), cell("markdown", "## 5. Drive the city"), cell("code", run), cell("markdown", "## 6. Results"), cell("code", table)]
for name, group in (("carla_city_test", cells), ("carla_film", film_cells), ("carla_causal", causal_cells), ("carla_traffic", traffic_cells)):
    group = [c | dict(id=f"city-{i}") for i, c in enumerate(group)]
    out = ROOT / f"{name}.ipynb"
    out.write_text(json.dumps({**note, "cells": group}, indent=1) + "\n")
    print("wrote", out.name, len(group), "cells")
