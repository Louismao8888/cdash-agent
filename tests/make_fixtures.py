"""Trim cached CDash days into small offline fixtures for the tests (run from the project root).

    .venv/bin/python tests/make_fixtures.py

Keeps only the builds/tests the tests need, from data/Albany/<day>/ into tests/fixtures/data/Albany/<day>/.
"""

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from daydata import short_build_name  # noqa: E402

SRC = ROOT / "data" / "Albany"
DST = Path(__file__).parent / "fixtures" / "data" / "Albany"
DAYS = ["2026-10-04", "2026-10-05", "2026-10-06", "2026-10-07", "2026-10-08", "2026-10-09", "2026-10-10"]
# (site, short build name) -> test-name regex to keep (None = all tests of the build)
KEEP = {
    ("blake.sandia.gov", "AlbanyPerfTests-gcc-12.2.0-Release-sfad"): re.compile(r"^(humboldt-1-10km_cop|ant-8-30km_pop_np|green-1-10km_vel_gpu)"),
    ("frontier", "AlbanyPerfTests-frontier-sfad"): re.compile(r"^(ant-8-30km_pop_np16|green-1-10km_pop_np16|humboldt-1-10km_cop_fe)"),
    ("pm-gpu", "Albany-gcc-cuda"): re.compile(r"^(corePDEs_SteadyHeat2DSS$|landIce_EllipticMockModel_fwd$)"),
    ("blake.sandia.gov", "Albany-gcc-12.2.0-Release"): re.compile(r"^(landIce_EllipticMockModel_fwd$|corePDEs_SteadyHeat2D_RegressFail$|PyAlbany_ExtremeEvent$|LandIce_FO_Dome_Ascii$)"),
}

for day in DAYS:
    snap = json.loads((SRC / day / "snapshot.json").read_text())
    outputs = json.loads((SRC / day / "outputs.json").read_text())
    builds = [b for b in snap["builds"] if (b["site"], short_build_name(b["name"])) in KEEP]
    bids = {b["id"]: KEEP[(b["site"], short_build_name(b["name"]))] for b in builds}
    tests = [t for t in snap["tests"] if t["build_id"] in bids and bids[t["build_id"]].search(t["name"])]
    keep_out = {t["id"]: outputs.get(t["id"], "") for t in tests}
    for b in builds:
        if f"configure:{b['id']}" in outputs:
            log = outputs[f"configure:{b['id']}"]
            keep = re.compile(r"GIT_COMMIT_ID|Base Git Repo|Current Git SHA|Trilinos_PACKAGE_LIST|version details|"
                              r"^[0-9a-f]{7,40} \[")
            lines = log.splitlines()
            keep_out[f"configure:{b['id']}"] = "\n".join(
                ln for i, ln in enumerate(lines) if keep.search(ln) or (i and "Base Git Repo" in lines[i - 1]))
    snap = {**snap, "builds": builds, "tests": tests}
    out = DST / day
    out.mkdir(parents=True, exist_ok=True)
    (out / "snapshot.json").write_text(json.dumps(snap, indent=1))
    (out / "outputs.json").write_text(json.dumps(keep_out))
    print(day, len(builds), "builds", len(tests), "tests", sum(len(v) for v in keep_out.values()) // 1024, "KB outputs")
