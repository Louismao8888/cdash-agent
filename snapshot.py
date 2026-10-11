"""Fetch everything CDash has for one project on one "testing day" and cache it locally.

A CDash testing day for date D runs from (D-1 at nightlyTime) to (D at nightlyTime),
in the project's timezone. For Albany that is 21:00 America/New_York, so date D
matches what https://my.cdash.org/index.php?project=Albany&date=D shows.

Layout on disk:
    data/<project>/<YYYY-MM-DD>/snapshot.json   builds, tests, sites (compact; fed to tools)
    data/<project>/<YYYY-MM-DD>/outputs.json    full test outputs + configure logs (looked up on demand)

Usage:
    python snapshot.py 2026-10-03 [--refresh]
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, time, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

from cdash_client import CDASH_URL, CDashClient

DEFAULT_PROJECT_ID = "688"  # Albany on my.cdash.org
DATA_DIR = Path(__file__).parent / "data"

# Banner Albany prints at startup. Passed-test output is truncated by CTest to 1024 bytes,
# so on some machines only failed tests still carry it; we take the majority per build.
HEADER_PATTERNS = {
    "trilinos_commit": re.compile(r"Trilinos git commit id\s*-+\s*(\S+)"),
    "albany_commit": re.compile(r"Albany git commit id\s*-+\s*(\S+)"),
    "albany_branch": re.compile(r"Albany git branch\s*-+\s*(\S+)"),
    "compiler": re.compile(r"Albany cxx compiler\s*-+\s*(.+)"),
    "fad_type": re.compile(r"Albany FadType\s*-+\s*(\S+)"),
}
TRUNCATION_MARKER = "This part of the test output was removed"


def parse_header(output: str) -> dict[str, str]:
    # Not just the first few KB: on Cray systems an MPICH env dump precedes the banner.
    found = {}
    for key, pat in HEADER_PATTERNS.items():
        m = pat.search(output)
        if m:
            found[key] = m.group(1).strip()
    return found


def parse_nightly(nightly: str) -> tuple[time, ZoneInfo]:
    # CDash returns e.g. "21:00:00 America/New_York"
    clock, _, tz = nightly.partition(" ")
    hh, mm, ss = (int(x) for x in clock.split(":"))
    return time(hh, mm, ss), ZoneInfo(tz or "UTC")


def day_window(day: date, nightly: str) -> tuple[datetime, datetime]:
    t, tz = parse_nightly(nightly)
    end = datetime.combine(day, t, tzinfo=tz)
    return end - timedelta(days=1), end


def snapshot_dir(project_name: str, day: date) -> Path:
    return DATA_DIR / project_name / day.isoformat()


def _round(x):
    return None if x is None else round(float(x), 3)


def _summarize_test(raw: dict, build: dict) -> dict:
    output = raw.get("output") or ""
    mean, std, t = raw.get("meanRunningTime"), raw.get("stdDevRunningTime"), raw.get("runningTime")
    rec = {
        "id": raw["id"],
        "name": raw["name"],
        "build_id": build["id"],
        "build_name": build["name"],
        "site": build["site"],
        "status": raw["status"],
        "details": raw.get("details"),
        "time_s": _round(t),
        "cdash_mean_s": _round(mean),
        "cdash_std_s": _round(std),
        "time_status": raw.get("timeStatusCategory"),
        "ratio_to_mean": _round(t / mean) if t and mean else None,
        "labels": [e["node"]["text"] for e in (raw.get("labels") or {}).get("edges", [])],
        "measurements": {
            m["name"]: m["value"] for m in raw.get("testMeasurements") or [] if m["name"] != "Environment"
        },
        "command": raw.get("command"),
        "output_chars": len(output),
        "output_truncated": TRUNCATION_MARKER in output,
    }
    return rec


def _fetch_build(client: CDashClient, b: dict) -> tuple[dict, list[dict], dict[str, str]]:
    build = {
        "id": b["id"],
        "name": b["name"],
        "type": b["buildType"],
        "site": b["site"]["name"],
        "site_id": b["site"]["id"],
        "start": b["startTime"],
        "end": b["endTime"],
        "os": " ".join(x for x in [b.get("operatingSystemName"), b.get("operatingSystemRelease"),
                                   b.get("operatingSystemPlatform")] if x),
        "compiler": " ".join(x for x in [b.get("compilerName"), b.get("compilerVersion")] if x) or None,
        "configure_errors": b["configureErrorsCount"],
        "configure_warnings": b["configureWarningsCount"],
        "configure_duration_s": b.get("configureDuration"),
        "build_errors": b["buildErrorsCount"],
        "build_warnings": b["buildWarningsCount"],
        "build_duration_s": b.get("buildDuration"),
        "tests_passed": b["passedTestsCount"],
        "tests_failed": b["failedTestsCount"],
        "tests_not_run": b["notRunTestsCount"],
        "tests_time_status_failed": b["timeStatusFailedTestsCount"],
        "test_duration_s": b.get("testDuration"),
        "configure_command": (b.get("configure") or {}).get("command"),
        "configure_return": (b.get("configure") or {}).get("returnValue"),
        "url": f"{CDASH_URL}/builds/{b['id']}",
    }
    outputs: dict[str, str] = {}
    tests: list[dict] = []
    headers: list[dict] = []
    for raw in client.iter_build_tests(b["id"]):
        tests.append(_summarize_test(raw, build))
        out = raw.get("output") or ""
        outputs[raw["id"]] = out
        h = parse_header(out)
        if h:
            headers.append(h)

    # Most common banner values across the build's tests = the code versions this build ran.
    versions = {}
    for key in HEADER_PATTERNS:
        vals = Counter(h[key] for h in headers if key in h)
        if vals:
            versions[key] = vals.most_common(1)[0][0]
    build["versions"] = versions

    extras = client.get_build_extras(b["id"])
    if (extras.get("configure") or {}).get("log"):
        outputs[f"configure:{b['id']}"] = extras["configure"]["log"]
    build["notes"] = [n["node"] for n in extras["notes"]["edges"]]
    build["build_error_samples"] = [
        {k: (v[:1500] if isinstance(v, str) else v) for k, v in e["node"].items()}
        for e in extras["buildErrors"]["edges"]
    ]
    return build, tests, outputs


def fetch_snapshot(day: date, project_id: str = DEFAULT_PROJECT_ID, client: CDashClient | None = None,
                   log=print) -> tuple[dict, dict[str, str]]:
    client = client or CDashClient()
    project = client.get_project(project_id)
    start, end = day_window(day, project["nightlyTime"])
    log(f"[snapshot] {project['name']} {day}: builds from {start.isoformat()} to {end.isoformat()}")

    build_nodes = list(client.iter_builds(project_id, start.isoformat(), end.isoformat()))
    log(f"[snapshot] {len(build_nodes)} builds; fetching tests ...")

    builds, tests, outputs = [], [], {}
    with ThreadPoolExecutor(max_workers=4) as pool:
        for build, btests, bout in pool.map(lambda b: _fetch_build(client, b), build_nodes):
            builds.append(build)
            tests.extend(btests)
            outputs.update(bout)
            log(f"  - {build['name']} @ {build['site']}: {len(btests)} tests")

    sites = {}
    for site_id in sorted({b["site_id"] for b in builds}):
        s = client.get_site(site_id)
        sites[s["name"]] = s.get("mostRecentInformation")

    builds.sort(key=lambda b: b["start"])
    now = datetime.now(tz=end.tzinfo)
    snap = {
        "project": project["name"],
        "project_id": project_id,
        "cdash_url": CDASH_URL,
        "repositories": [e["node"]["url"] for e in project["repositories"]["edges"]],
        "date": day.isoformat(),
        "window_start": start.isoformat(),
        "window_end": end.isoformat(),
        "complete": now >= end,  # False while the testing day is still in progress
        "fetched_at": now.isoformat(timespec="seconds"),
        "builds": builds,
        "tests": tests,
        "sites": sites,
    }
    return snap, outputs


def load_or_fetch(day: date, project_name: str = "Albany", project_id: str = DEFAULT_PROJECT_ID,
                  refresh: bool = False, log=print) -> tuple[dict, dict[str, str]]:
    d = snapshot_dir(project_name, day)
    snap_path, out_path = d / "snapshot.json", d / "outputs.json"
    if not refresh and snap_path.exists() and out_path.exists():
        snap = json.loads(snap_path.read_text())
        if snap.get("complete"):
            log(f"[snapshot] loaded cached {snap_path}")
            return snap, json.loads(out_path.read_text())
        log("[snapshot] cached day was still in progress; refetching")
    snap, outputs = fetch_snapshot(day, project_id, log=log)
    d.mkdir(parents=True, exist_ok=True)
    snap_path.write_text(json.dumps(snap, indent=1))
    out_path.write_text(json.dumps(outputs))
    log(f"[snapshot] saved {snap_path} ({len(snap['builds'])} builds, {len(snap['tests'])} tests)")
    return snap, outputs


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("date", type=date.fromisoformat)
    p.add_argument("--refresh", action="store_true", help="ignore the local cache")
    args = p.parse_args(argv)
    snap, _ = load_or_fetch(args.date, refresh=args.refresh)
    status = Counter(t["status"] for t in snap["tests"])
    print(f"{snap['date']}: {len(snap['builds'])} builds, {len(snap['tests'])} tests {dict(status)}")


if __name__ == "__main__":
    sys.exit(main())
