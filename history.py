"""Multi-day access to cached CDash snapshots: one Run per (site, build, test) per day.

- TestKey(site, build, test) identifies a test series across days; `build` is the build name without
  the kernel-version part (daydata.short_build_name). Build names were stable over the cached days.
- One build can hold several submissions of the same test (CDash appends resubmitted results to the
  same build; 370 such tests on 2026-10-07). We keep the latest attempt that is not NOT_RUN, ordered by
  test id, and record all attempts.
- Code versions per test, in order of trust: the test's own Albany banner, the banner majority of its
  submission batch (tests of one submission have contiguous ids), the build's configure log (only when
  the build has a single batch), the build-wide banner majority.
- Parsed facts (comparisons, failure kind, response values, banners) are derived from outputs.json once
  per day and cached in extracts.json, so scans over many days only read snapshot.json + extracts.json.
"""

from __future__ import annotations

import json
import os
from collections import Counter, OrderedDict
from dataclasses import asdict, dataclass, field
from datetime import date, timedelta
from pathlib import Path
from typing import NamedTuple

import failparse
from daydata import DayData, short_build_name
from snapshot import DATA_DIR, DEFAULT_PROJECT_ID, load_or_fetch, load_snapshot, snapshot_dir

BATCH_GAP = 1000  # test-id gap that separates two submissions inside one build


class TestKey(NamedTuple):
    site: str
    build: str
    test: str
    __test__ = False  # not a pytest test class

    def label(self) -> str:
        return f"{self.test} @ {self.site} / {self.build}"


@dataclass
class Run:
    day: str
    key: TestKey
    test_id: str
    build_id: str
    build_name: str
    build_start: str | None
    stamp: str | None
    status: str
    details: str | None
    time_s: float | None
    albany: str | None
    trilinos: str | None
    version_source: str
    attempts: list[str] = field(default_factory=list)
    attempt_statuses: list[str] = field(default_factory=list)
    kind: str | None = None
    evidence: str = ""
    comparisons: list[dict] = field(default_factory=list)
    counts: tuple | None = None          # (attempted, failed) comparison counts
    responses: dict = field(default_factory=dict)
    command: str | None = None
    path: str | None = None
    output_truncated: bool = False

    @property
    def flaky_in_build(self) -> bool:
        return "PASSED" in self.attempt_statuses and "FAILED" in self.attempt_statuses

    def url(self) -> str:
        return f"https://my.cdash.org/tests/{self.test_id}"

    def to_dict(self) -> dict:
        d = asdict(self)
        d["key"] = list(self.key)
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "Run":
        d = dict(d)
        d["key"] = TestKey(*d["key"])
        d["counts"] = tuple(d["counts"]) if d.get("counts") else None
        return cls(**d)


def _write_json_atomic(path: Path, obj) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj))
    os.replace(tmp, path)


def compute_extracts(snap: dict, outputs: dict[str, str]) -> dict:
    builds = {b["id"]: b for b in snap["builds"]}
    tests = {}
    for t in snap["tests"]:
        out = outputs.get(t["id"], "")
        rec: dict = {}
        banner = failparse.banner_versions(out)
        if banner:
            rec["banner"] = banner
        comps = failparse.parse_comparisons(out) if t["status"] == "FAILED" else []
        if comps:
            rec["comparisons"] = [c.to_dict() for c in comps]
        att, fail = failparse.comparison_counts(out)
        if att is not None:
            rec["counts"] = [att, fail]
        resp = failparse.parse_responses(out)
        if resp:
            rec["responses"] = resp
        kind, ev = failparse.classify(t, out, builds.get(t["build_id"]), comps)
        if kind:
            rec["kind"], rec["evidence"] = kind, ev
        if rec:
            tests[t["id"]] = rec
    bext = {}
    for b in snap["builds"]:
        cfg = failparse.configure_versions(outputs.get(f"configure:{b['id']}", ""))
        if cfg:
            bext[b["id"]] = {"configure": cfg}
    return {"parser_version": failparse.PARSER_VERSION, "fetched_at": snap.get("fetched_at"),
            "tests": tests, "builds": bext}


def _batches(tests: list[dict]) -> list[list[dict]]:
    ts = sorted(tests, key=lambda t: int(t["id"]))
    out: list[list[dict]] = []
    for t in ts:
        if out and int(t["id"]) - int(out[-1][-1]["id"]) <= BATCH_GAP:
            out[-1].append(t)
        else:
            out.append([t])
    return out


def _majority(values: list[str]) -> str | None:
    return Counter(values).most_common(1)[0][0] if values else None


def build_runs(snap: dict, ext: dict) -> dict[TestKey, Run]:
    builds = {b["id"]: b for b in snap["builds"]}
    by_build: dict[str, list[dict]] = {}
    for t in snap["tests"]:
        by_build.setdefault(t["build_id"], []).append(t)

    runs: dict[TestKey, Run] = {}
    for bid, btests in by_build.items():
        b = builds[bid]
        batches = _batches(btests)
        cfg = ext["builds"].get(bid, {}).get("configure", {})
        build_banner = b.get("versions", {})
        batch_of: dict[str, int] = {}
        batch_major: list[dict] = []
        for i, batch in enumerate(batches):
            for t in batch:
                batch_of[t["id"]] = i
            bn = [ext["tests"].get(t["id"], {}).get("banner", {}) for t in batch]
            batch_major.append({k: _majority([x[k] for x in bn if k in x]) for k in ("albany_commit", "trilinos_commit")})

        def versions(t: dict) -> tuple[str | None, str | None, str]:
            own = ext["tests"].get(t["id"], {}).get("banner", {})
            if own.get("albany_commit"):
                return own["albany_commit"], own.get("trilinos_commit"), "test banner"
            bm = batch_major[batch_of[t["id"]]]
            if bm.get("albany_commit"):
                return bm["albany_commit"], bm.get("trilinos_commit"), "submission banner"
            if cfg.get("albany_commit") and len(batches) == 1:
                return cfg["albany_commit"], cfg.get("trilinos_commit"), "configure log"
            if build_banner.get("albany_commit"):
                return build_banner["albany_commit"], build_banner.get("trilinos_commit"), "build banner"
            if cfg:
                return cfg.get("albany_commit"), cfg.get("trilinos_commit"), "configure log (multi-submission build)"
            return None, None, "unknown"

        by_name: dict[str, list[dict]] = {}
        for t in sorted(btests, key=lambda t: int(t["id"])):
            by_name.setdefault(t["name"], []).append(t)
        for name, attempts in by_name.items():
            real = [t for t in attempts if t["status"] != "NOT_RUN"]
            t = (real or attempts)[-1]
            e = ext["tests"].get(t["id"], {})
            alb, tri, src = versions(t)
            key = TestKey(b["site"], short_build_name(b["name"]), name)
            run = Run(
                day=snap["date"], key=key, test_id=t["id"], build_id=bid, build_name=b["name"],
                build_start=b.get("start"), stamp=b.get("stamp"), status=t["status"], details=t.get("details"),
                time_s=t.get("time_s"), albany=alb, trilinos=tri, version_source=src,
                attempts=[x["id"] for x in attempts], attempt_statuses=[x["status"] for x in attempts],
                kind=e.get("kind"), evidence=e.get("evidence", ""), comparisons=e.get("comparisons", []),
                counts=tuple(e["counts"]) if e.get("counts") else None,
                responses={int(k): v for k, v in e.get("responses", {}).items()},
                command=t.get("command"), path=t.get("path"), output_truncated=t.get("output_truncated", False),
            )
            prev = runs.get(key)
            # Two builds of one series on the same day (not seen so far): keep the later build.
            if prev is None or (run.build_start or "") >= (prev.build_start or ""):
                runs[key] = run
    return runs


class DayStore:
    """Cached days of one CDash project. offline=True never touches the network or rewrites snapshots."""

    def __init__(self, project: str = "Albany", project_id: str = DEFAULT_PROJECT_ID, offline: bool = False,
                 log=lambda *_: None, data_dir: Path | None = None):
        self.project, self.project_id, self.offline, self.log = project, project_id, offline, log
        self.data_dir = data_dir or DATA_DIR
        self._snaps: dict[str, dict | None] = {}
        self._runs: dict[str, dict[TestKey, Run]] = {}
        self._days: OrderedDict[str, DayData] = OrderedDict()

    def _dir(self, d: date) -> Path:
        if self.data_dir == DATA_DIR:
            return snapshot_dir(self.project, d)
        return self.data_dir / self.project / d.isoformat()

    def cached_days(self) -> list[date]:
        root = self.data_dir / self.project
        if not root.exists():
            return []
        return sorted(date.fromisoformat(p.name) for p in root.iterdir() if (p / "snapshot.json").exists())

    def snapshot(self, d: date) -> dict | None:
        k = d.isoformat()
        if k not in self._snaps:
            try:
                if self.data_dir != DATA_DIR:  # test fixtures: plain read
                    p = self._dir(d) / "snapshot.json"
                    self._snaps[k] = json.loads(p.read_text()) if p.exists() else None
                else:
                    self._snaps[k] = load_snapshot(d, self.project, self.project_id, offline=self.offline, log=self.log)
            except FileNotFoundError:
                self._snaps[k] = None
        return self._snaps[k]

    def outputs(self, d: date) -> dict[str, str]:
        p = self._dir(d) / "outputs.json"
        return json.loads(p.read_text()) if p.exists() else {}

    def extracts(self, d: date) -> dict | None:
        snap = self.snapshot(d)
        if snap is None:
            return None
        p = self._dir(d) / "extracts.json"
        if p.exists():
            ext = json.loads(p.read_text())
            if ext.get("parser_version") == failparse.PARSER_VERSION and ext.get("fetched_at") == snap.get("fetched_at"):
                return ext
        ext = compute_extracts(snap, self.outputs(d))
        _write_json_atomic(p, ext)
        return ext

    def runs(self, d: date) -> dict[TestKey, Run]:
        k = d.isoformat()
        if k not in self._runs:
            snap, ext = self.snapshot(d), self.extracts(d)
            self._runs[k] = build_runs(snap, ext) if snap else {}
        return self._runs[k]

    def day(self, d: date) -> DayData:
        """Full DayData (loads outputs.json, 13-46 MB) for the day-level tools; keeps the last 3 days."""
        k = d.isoformat()
        if k in self._days:
            self._days.move_to_end(k)
            return self._days[k]
        if self.data_dir != DATA_DIR:
            snap, outputs = self.snapshot(d), self.outputs(d)
            if snap is None:
                raise FileNotFoundError(f"no cached CDash snapshot for {d}")
        else:
            snap, outputs = load_or_fetch(d, self.project, self.project_id, offline=self.offline, log=self.log)
            self._snaps[k] = snap
        dd = DayData(snap, outputs, offline=self.offline)
        self._days[k] = dd
        while len(self._days) > 3:
            self._days.popitem(last=False)
        return dd

    def output(self, d: date, test_id: str) -> str:
        k = d.isoformat()
        if k in self._days:
            return self._days[k].outputs.get(str(test_id), "")
        return self.outputs(d).get(str(test_id), "")

    def build(self, d: date, build_id: str) -> dict | None:
        snap = self.snapshot(d)
        return next((b for b in snap["builds"] if b["id"] == str(build_id)), None) if snap else None

    def previous_build(self, d: date, build: dict, lookback: int = 3) -> dict | None:
        """The same build (name and site) on the closest earlier cached day, if any."""
        for i in range(1, lookback + 1):
            snap = self.snapshot(d - timedelta(days=i))
            for b in (snap or {}).get("builds", []):
                if b["name"] == build["name"] and b["site"] == build["site"]:
                    return b
        return None

    def find_test_day(self, test_id: str, around: date | None = None, span: int = 30) -> date | None:
        """Which cached day holds a test id (ids grow over time, so search outward from `around`)."""
        days = self.cached_days()
        if around:
            days.sort(key=lambda d: abs((d - around).days))
        for d in days[:span]:
            snap = self.snapshot(d)
            if snap and any(t["id"] == str(test_id) for t in snap["tests"]):
                return d
        return None

    def series(self, key: TestKey, end: date, lookback: int = 14) -> list[Run]:
        out = []
        for i in range(lookback, -1, -1):
            r = self.runs(end - timedelta(days=i)).get(key)
            if r:
                out.append(r)
        return out
