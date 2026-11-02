"""Fetch everything CDash has for one project on one "testing day" and cache it locally.

A CDash testing day for date D runs from (D-1 at nightlyTime) to (D at nightlyTime),
in the project's timezone. For Albany that is 21:00 America/New_York, so date D
matches what https://my.cdash.org/index.php?project=Albany&date=D shows.

Layout on disk:
    data/<project>/<YYYY-MM-DD>/snapshot.json   builds, tests, sites (compact; fed to tools)
    data/<project>/<YYYY-MM-DD>/outputs.json    full test outputs + configure logs (looked up on demand)

Usage:
    python snapshot.py 2026-10-03 [--refresh]
    python snapshot.py 2026-09-27 2026-10-10      # a range of days
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, time, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

from cdash_client import CDASH_URL, CDashClient, cdash_time

DEFAULT_PROJECT_ID = "688"  # Albany on my.cdash.org
DATA_DIR = Path(__file__).parent / "data"
# v2: corrected build times (see cdash_client.cdash_time), build stamp, test path, day membership
# decided locally from corrected start times.
SCHEMA_VERSION = 2
# Builds keep receiving resubmitted test results for hours after the testing day ends (e.g. a
# pm-gpu build started 22:17 ET got its second batch of results at 15:48 ET the next day).
SETTLE = timedelta(hours=12)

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
        "path": raw.get("path"),  # CTest working dir relative to the build dir, e.g. ./tests/landIce/FO_GIS
        "output_chars": len(output),
        "output_truncated": TRUNCATION_MARKER in output,
    }
    return rec


def _local_iso(value: str | None, tz: ZoneInfo) -> str | None:
    t = cdash_time(value)
    return t.astimezone(tz).isoformat() if t else None


def _fetch_build(client: CDashClient, b: dict, tz: ZoneInfo) -> tuple[dict, list[dict], dict[str, str]]:
    build = {
        "id": b["id"],
        "name": b["name"],
        "type": b["buildType"],
        "stamp": b.get("stamp"),  # CTest build stamp, e.g. 20261007-0100-Nightly
        "site": b["site"]["name"],
        "site_id": b["site"]["id"],
        "start": _local_iso(b["startTime"], tz),  # project timezone, corrected
        "end": _local_iso(b["endTime"], tz),
        "submitted": _local_iso(b.get("submissionTime"), tz),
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
    # Errors only (snapshots fetched before this change mix in warnings; daydata.DayData.build_errors copes).
    build["build_error_samples"] = [
        {k: (v[:1500] if isinstance(v, str) else v) for k, v in e["node"].items()}
        for e in extras["buildErrors"]["edges"]
    ]
    build["build_warning_samples"] = [
        {k: (v[:800] if isinstance(v, str) else v) for k, v in e["node"].items()}
        for e in extras["buildWarnings"]["edges"]
    ]
    return build, tests, outputs


def fetch_snapshot(day: date, project_id: str = DEFAULT_PROJECT_ID, client: CDashClient | None = None,
                   log=print) -> tuple[dict, dict[str, str]]:
    client = client or CDashClient()
    project = client.get_project(project_id)
    start, end = day_window(day, project["nightlyTime"])
    tz = start.tzinfo
    log(f"[snapshot] {project['name']} {day}: builds from {start.isoformat()} to {end.isoformat()}")

    # CDash's timestamps are mislabelled (see cdash_time), so query a wider range and decide day
    # membership locally from the corrected start time.
    margin = timedelta(hours=6)
    nodes = client.iter_builds(project_id, (start - margin).isoformat(), (end + margin).isoformat())
    build_nodes = [b for b in nodes if start <= cdash_time(b["startTime"]) < end]
    log(f"[snapshot] {len(build_nodes)} builds; fetching tests ...")

    builds, tests, outputs = [], [], {}
    with ThreadPoolExecutor(max_workers=4) as pool:
        for build, btests, bout in pool.map(lambda b: _fetch_build(client, b, tz), build_nodes):
            builds.append(build)
            tests.extend(btests)
            outputs.update(bout)
            log(f"  - {build['name']} @ {build['site']}: {len(btests)} tests")

    sites = {}
    for site_id in sorted({b["site_id"] for b in builds}):
        s = client.get_site(site_id)
        sites[s["name"]] = s.get("mostRecentInformation")

    builds.sort(key=lambda b: b["start"])
    now = datetime.now(tz=tz)
    snap = {
        "schema_version": SCHEMA_VERSION,
        "project": project["name"],
        "project_id": project_id,
        "cdash_url": CDASH_URL,
        "repositories": [e["node"]["url"] for e in project["repositories"]["edges"]],
        "date": day.isoformat(),
        "window_start": start.isoformat(),
        "window_end": end.isoformat(),
        # False while the day is in progress or results may still be resubmitted (SETTLE).
        "complete": now >= end + SETTLE,
        "fetched_at": now.isoformat(timespec="seconds"),
        "builds": builds,
        "tests": tests,
        "sites": sites,
    }
    return snap, outputs


def _write_atomic(path: Path, text: str) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text)
    os.replace(tmp, path)


def _is_current(snap: dict) -> bool:
    return snap.get("complete") and snap.get("schema_version", 1) >= SCHEMA_VERSION


def load_snapshot(day: date, project_name: str = "Albany", project_id: str = DEFAULT_PROJECT_ID,
                  offline: bool = False, log=print) -> dict:
    """snapshot.json only (about 1 MB/day), for scans over many days. Fetches if needed unless offline."""
    path = snapshot_dir(project_name, day) / "snapshot.json"
    if path.exists():
        snap = json.loads(path.read_text())
        if offline or _is_current(snap):
            return snap
    if offline:
        raise FileNotFoundError(f"no cached CDash snapshot for {day} (offline mode)")
    snap, _ = load_or_fetch(day, project_name, project_id, refresh=True, log=log)
    return snap


def load_outputs(day: date, project_name: str = "Albany") -> dict[str, str]:
    path = snapshot_dir(project_name, day) / "outputs.json"
    return json.loads(path.read_text()) if path.exists() else {}


def load_or_fetch(day: date, project_name: str = "Albany", project_id: str = DEFAULT_PROJECT_ID,
                  refresh: bool = False, offline: bool = False, log=print) -> tuple[dict, dict[str, str]]:
    """Cached snapshot + outputs. Refetches days that were still in progress or use an older schema.
    In offline mode it never touches the network and never overwrites the cache."""
    d = snapshot_dir(project_name, day)
    snap_path, out_path = d / "snapshot.json", d / "outputs.json"
    if not refresh and snap_path.exists() and out_path.exists():
        snap = json.loads(snap_path.read_text())
        if offline or _is_current(snap):
            log(f"[snapshot] loaded cached {snap_path}")
            return snap, json.loads(out_path.read_text())
        reason = "still in progress" if not snap.get("complete") else "an older format"
        log(f"[snapshot] cached day is {reason}; refetching")
    if offline:
        raise FileNotFoundError(f"no cached CDash snapshot for {day} (offline mode)")
    snap, outputs = fetch_snapshot(day, project_id, log=log)
    d.mkdir(parents=True, exist_ok=True)
    _write_atomic(out_path, json.dumps(outputs))
    _write_atomic(snap_path, json.dumps(snap, indent=1))
    log(f"[snapshot] saved {snap_path} ({len(snap['builds'])} builds, {len(snap['tests'])} tests)")
    return snap, outputs


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("date", type=date.fromisoformat)
    p.add_argument("until", nargs="?", type=date.fromisoformat, help="optional last date of a range")
    p.add_argument("--refresh", action="store_true", help="ignore the local cache")
    args = p.parse_args(argv)
    d = args.date
    while d <= (args.until or args.date):
        snap, _ = load_or_fetch(d, refresh=args.refresh)
        status = Counter(t["status"] for t in snap["tests"])
        print(f"{snap['date']}: {len(snap['builds'])} builds, {len(snap['tests'])} tests {dict(status)}")
        d += timedelta(days=1)


if __name__ == "__main__":
    sys.exit(main())
