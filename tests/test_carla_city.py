"""The CARLA adapter, driven in a tiny stand-in for CARLA. This checks our code, not CARLA itself."""
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def test_drives_the_stand_in_city_and_stops_at_red(tmp_path):
    env = os.environ | {"PYTHONPATH": f"{ROOT / 'tests' / 'stand_in'}:{ROOT}"}
    cmd = [sys.executable, "-m", "cmdrive.carla_city", "--out", str(tmp_path), "--routes", "2", "--cars", "8", "--people", "3",
           "--metres", "300", "--films", "0", "--seconds", "120"]
    subprocess.run(cmd, env=env, check=True, timeout=120, cwd=ROOT)
    rows = json.loads((tmp_path / "city.json").read_text())["routes"]
    assert [r["outcome"] for r in rows] == ["arrived", "arrived"]
    assert all(r["red_lights_run"] == 0 and r["lane_offset_m"] < 0.3 for r in rows)


def test_waits_for_a_server_that_starts_late(tmp_path):
    env = os.environ | {"PYTHONPATH": f"{ROOT / 'tests' / 'stand_in'}:{ROOT}", "STAND_IN_STARTS_AFTER": "3"}
    code = "from cmdrive.carla_city import connect; print(connect(20).get_server_version())"
    done = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=60, cwd=ROOT)
    assert done.stdout.split()[-1:] == ["fake"], done.stderr


def test_the_notebook_holds_the_current_code():
    cells = json.loads((ROOT / "carla_city_test.ipynb").read_text())["cells"]
    text = "".join("".join(c["source"]) for c in cells)
    for name in ("planner.py", "carla_city.py"):
        assert repr((ROOT / "cmdrive" / name).read_text()) in text, "run tools/build_carla_notebook.py again"
