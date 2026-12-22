"""Offline, read-only transfer check. Standard library only. Does not start training."""
from __future__ import annotations

import csv
import hashlib
import platform
import shutil
import sys
from collections import Counter
from importlib import metadata
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
BRANCHES = ("fast", "temporal", "socioeconomic", "static")
FIRST = ("CTRL", "CORE", "CORE_TS")


def csv_rows(name):
    with (HERE / name).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read_plan():
    channels = csv_rows("channels.csv")
    experiments = csv_rows("experiments.csv")
    names = {x["channel"] for x in channels}
    require(len(names) == len(channels) == 176, "expected 176 distinct candidate channels")
    require([int(x["order"]) for x in channels] == list(range(1,177)), "restore channel order")
    blocks = {x["block"] for x in channels}
    plan = {}
    for e in experiments:
        name = e["experiment"]
        chosen = e["blocks"].split("+")
        require(name not in plan and len(chosen) == len(set(chosen)) and set(chosen) <= blocks, name)
        rows = [x for x in channels if x["block"] in chosen]
        selected = {x["channel"] for x in rows}
        require(all(not x["mask"] or x["mask"] in selected for x in rows), "missing mask: "+name)
        dims = Counter(x["branch"] for x in rows)
        require(set(dims) <= set(BRANCHES) and all(dims[b]==int(e[b]) for b in BRANCHES), "bad dimensions: "+name)
        require(len(rows)==int(e["total"]), "bad total: "+name)
        require(e["allocation"] in ("area","mean3","mean4"), "bad allocation: "+name)
        if e["mobility"]=="none":
            require(not any(s.startswith("M_") for s in chosen), "missing mobility gate: "+name)
        plan[name] = dict(e, channels={b:[x["channel"] for x in rows if x["branch"]==b] for b in BRANCHES})
    require(len(plan)==24 and [int(plan[n]["total"]) for n in FIRST]==[77,133,147], "wrong plan")
    require({x["channel"] for x in channels}=={c for g in plan["ALL_TS"]["channels"].values() for c in g}, "ALL_TS mismatch")
    return plan


if __name__=="__main__":
    print("Python",platform.python_version(),platform.system(),platform.machine(),sys.executable)
    print("Free GiB:",round(shutil.disk_usage(ROOT).free/2**30,1))
    print("Required runtime (version detection only):")
    for dist in "numpy pandas scipy pyarrow geopandas shapely pyproj pyogrio fiona requests tqdm matplotlib tabulate torch".split():
        try:
            print(dist,metadata.version(dist))
        except metadata.PackageNotFoundError:
            print(dist,"MISSING")
    plan = read_plan()
    print("Registry OK:",len(plan),"experiments, first batch",FIRST)
    issues = []
    for name in ["0_obtain_data.py","1_build_grid_and_env.py","2_build_dataset.py","3_train_main_model.py",
                 "4_train_baselines.py","5_evaluate_and_report.py","src/common_utils.py","tools/prepare_mobility.py",
                 "tests/test_prepare_mobility.py","docs/spatiotemporal_plan/formula_check.py"]:
        if not (ROOT/name).is_file():
            issues.append("missing source: "+name)
    rows = csv_rows("inputs.csv")
    require(len(rows)==27 and len({r["path"] for r in rows})==27,"input manifest invalid")
    print("Checking 27 data files including SHA-256 ...",flush=True)
    for row in rows:
        path = (ROOT/row["path"]).resolve()
        require(path.is_relative_to((ROOT/"data").resolve()), "invalid manifest path")
        if not path.is_file():
            issues.append("missing: "+row["path"])
        elif path.stat().st_size!=int(row["bytes"]) or sha(path)!=row["sha256"]:
            issues.append("changed: "+row["path"])
    for name in ("call_taxonomy_v1.csv","crime_taxonomy_v1.csv","mobility_advan_v1.csv","poi_taxonomy_v1.csv"):
        if not (ROOT/"data"/"taxonomies"/name).is_file():
            issues.append("missing taxonomy: "+name)
    m = ROOT/"data"/"mobility"/"advan_weekly"
    print("Advan:", "files present, requires separate audit" if any(p.is_file() for p in m.rglob("*")) else "absent, optional")
    if issues:
        print("\n".join(issues))
        sys.exit(2)
    print("TRANSFER OK. Verify imports, GIS drivers and torch separately. No model was executed.")
