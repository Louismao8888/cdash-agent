"""Timer series of the nightly performance tests, from github.com/sandialabs/ali-perf-data.

Each perf machine pushes one JSON per night, ali/<machine dir>/ctest-YYYYMMDD.json:

    {"humboldt-1-10km_cop_fea_np96": {"case": ..., "np": 96, "passed": true, "date": 20260601,
        "Albany git commit id": "06013c7e4", "Trilinos git commit id": "a54dc0aed57", "Albany cxx compiler": ...,
        "max host memory": ..., "max kokkos memory": ...,
        "timers": {"Albany: Total Fill Time:": 9.84, "NOX Total Linear Solve:": 3.1, ...}}, ...}

This is the series the detector works on, so the agent reads the same numbers. Timer names: the detector and the
ali-perf-data reports use display names ("Total Fill Time", "MALI Total Time"); the JSON uses the timer keys. The
mapping is each machine's config.json (`names[i]` -> `timers[i]`, the 2025+ reports) plus the names of the older
reports (2022-2024, OLD_TIMERS). MALI cases carry no commit ids; for them the commits of the same machine's Albany
cases of the same night are used and marked as inferred.

The clone is blobless: the JSON files of a date range are downloaded in one batch the first time they are needed.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
from collections import Counter, OrderedDict
from datetime import date, timedelta

from perfdata import SITE_DIRS
from repos import GitError, LocalRepo

# Display name -> JSON timer key, as used by the ali-perf-data reports of 2022-2024 ("Timers" table of the report,
# with the trailing colon of the JSON key). The 2025+ names come from config.json at run time.
OLD_TIMERS = {
    "Total Time": "Albany Total Time:",
    "Setup Time": "Albany: Setup Time:",
    "Total Fill Time": "Albany: Total Fill Time:",
    "Residual Fill": "Albany Fill: Residual:",
    "Residual Fill Evaluate": "Albany Residual Fill: Evaluate:",
    "Residual Fill Export": "Albany Residual Fill: Export:",
    "Jacobian Fill": "Albany Fill: Jacobian:",
    "Jacobian Fill Evaluate": "Albany Jacobian Fill: Evaluate:",
    "Jacobian Fill Export": "Albany Jacobian Fill: Export:",
    "NOX Total Preconditioner Construction": "NOX Total Preconditioner Construction:",
    "NOX Total Linear Solve": "NOX Total Linear Solve:",
}
# Timers compared side by side for a case (the profile), most inclusive first.
PROFILE_TIMERS = ["MALI Total Time", "Albany Total Time", "Albany Setup Time", "Total Fill Time", "Residual Fill",
                  "Jacobian Fill", "NOX Total Preconditioner Construction", "NOX Total Linear Solve"]
_CTEST_RE = re.compile(r"ctest-(\d{8})\.json$")
REFRESH_S = 600     # at most one ali-perf-data fetch per 10 minutes when events are newer than the local data


def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", s.lower())


class PerfSeries:
    def __init__(self, repo: LocalRepo, log=lambda *_: None):
        self.repo, self.log = repo, log
        self._trees: dict[str, dict[str, str]] = {}          # machine dir -> {YYYY-MM-DD: blob oid}
        self._json: OrderedDict[str, dict | None] = OrderedDict()
        self._timer_maps: dict[str, dict[str, str]] = {}

    # ---- files -------------------------------------------------------------------------------------------

    def _ref(self) -> str:
        return self.repo.branch_ref

    def tree(self, site: str) -> dict[str, str]:
        d = SITE_DIRS.get(site)
        if d is None:
            return {}
        if d not in self._trees:
            self.repo.ensure()
            out = self.repo.git("ls-tree", self._ref(), f"ali/{d}/")
            files = {}
            for line in out.splitlines():
                meta, _, path = line.partition("\t")
                m = _CTEST_RE.search(path)
                if m:
                    s = m.group(1)
                    files[f"{s[:4]}-{s[4:6]}-{s[6:]}"] = meta.split()[2]
            self._trees[d] = files
        return self._trees[d]

    def latest_night(self, site: str | None = None) -> str | None:
        """Newest night with a timer file (for one machine, or any machine)."""
        sites = [site] if site else list(SITE_DIRS)
        return max((max(t) for s in sites if (t := self.tree(s))), default=None)

    def refresh_if_behind(self, d: date) -> bool:
        """Fetch ali-perf-data when no machine has timer files up to night `d` yet (throttled by the repository to one
        fetch per REFRESH_S). Returns True when it fetched and the file lists were re-read."""
        if self.repo is None or self.repo.offline:
            return False
        latest = self.latest_night()
        if latest is not None and latest >= d.isoformat():
            return False
        try:
            fetched = self.repo.fetch(max_age_s=REFRESH_S)
        except GitError as exc:
            self.log(f"[perf] could not refresh ali-perf-data: {exc}")
            return False
        if fetched:
            self._trees.clear()
        return fetched

    def _missing(self, oids: list[str]) -> list[str]:
        if not oids:
            return []
        env = {**os.environ, "GIT_NO_LAZY_FETCH": "1", "GIT_TERMINAL_PROMPT": "0"}
        p = subprocess.run(["git", "--git-dir", str(self.repo.path), "cat-file", "--batch-check"],
                           input="\n".join(oids) + "\n", capture_output=True, text=True, env=env, timeout=120)
        return [ln.split()[0] for ln in p.stdout.splitlines() if ln.endswith(" missing")]

    def prefetch(self, site: str, start: date, end: date) -> None:
        """Download the JSON files of [start, end] in one batch (no-op when present or offline)."""
        tree = self.tree(site)
        oids = [o for d, o in tree.items() if start.isoformat() <= d <= end.isoformat()]
        missing = self._missing(oids)
        if missing and not self.repo.offline:
            self.log(f"[perf] downloading {len(missing)} timer files of {site} ({start}..{end})")
            self.repo.git("-c", "fetch.negotiationAlgorithm=noop", "fetch", "-q", "--no-tags", "--no-write-fetch-head",
                          "--filter=blob:none", "origin", *missing, timeout=300)

    def day(self, site: str, d: date) -> dict | None:
        """The ctest JSON of one machine and night, or None (no run, or not downloadable offline)."""
        oid = self.tree(site).get(d.isoformat())
        if oid is None:
            return None
        if oid not in self._json:
            if self.repo.offline and self._missing([oid]):
                return None
            try:
                raw = self.repo.git("cat-file", "blob", oid, timeout=120)
                self._json[oid] = json.loads(raw)
            except (GitError, json.JSONDecodeError):
                self._json[oid] = None
            while len(self._json) > 400:
                self._json.popitem(last=False)
        return self._json[oid]

    # ---- timers ------------------------------------------------------------------------------------------

    def timer_map(self, site: str) -> dict[str, str]:
        d = SITE_DIRS.get(site, "")
        if d not in self._timer_maps:
            m = dict(OLD_TIMERS)
            try:
                raw = self.repo.show(self._ref(), f"ali/{d}/config.json")
                cfg = json.loads(raw) if raw else {}
                m.update(zip(cfg.get("names", []), cfg.get("timers", [])))
            except (GitError, json.JSONDecodeError):
                pass
            self._timer_maps[d] = m
        return self._timer_maps[d]

    def timer_key(self, site: str, name: str, entry: dict | None = None) -> str | None:
        """The JSON key of a timer given its display name (or its key). With `entry`, only keys it has."""
        m = self.timer_map(site)
        keys = set((entry or {}).get("timers", {})) or None
        cands = [m[name]] if name in m else []
        cands.append(name)                                   # already a key
        cands += [k for n, k in m.items() if _norm(n) == _norm(name)]
        for c in cands:
            if keys is None or c in keys:
                return c
        if keys:
            hit = [k for k in keys if _norm(k) == _norm(name)]
            if hit:
                return hit[0]
        return None

    # ---- queries -----------------------------------------------------------------------------------------

    def sites_with(self, case: str, start: date, end: date) -> list[str]:
        """Machines that ran `case` on some night in [start, end]."""
        out = []
        for site in SITE_DIRS:
            days = [d for d in self.tree(site) if start.isoformat() <= d <= end.isoformat()]
            if not days:
                continue
            self.prefetch(site, start, end)
            if any(case in (self.day(site, date.fromisoformat(d)) or {}) for d in days):
                out.append(site)
        return out

    def runs(self, site: str, case: str, start: date, end: date) -> list[tuple[date, dict]]:
        """(night, entry) of `case` on `site` for every night in [start, end] that has it."""
        self.prefetch(site, start, end)
        out = []
        for d in sorted(x for x in self.tree(site) if start.isoformat() <= x <= end.isoformat()):
            e = (self.day(site, date.fromisoformat(d)) or {}).get(case)
            if e is not None:
                out.append((date.fromisoformat(d), e))
        return out

    def value(self, site: str, entry: dict, timer: str) -> float | None:
        key = self.timer_key(site, timer, entry)
        v = entry.get("timers", {}).get(key) if key else None
        return float(v) if isinstance(v, (int, float)) else None

    def commits(self, site: str, d: date, entry: dict) -> dict:
        """{"albany", "trilinos", "source"} for one run. MALI entries have no commit ids: use the commits of the
        same machine's other cases that night (one nightly build), marked as inferred."""
        a, t = entry.get("Albany git commit id"), entry.get("Trilinos git commit id")
        if a or t:
            return {"albany": a, "trilinos": t, "source": "ctest json"}
        pairs = Counter((e.get("Albany git commit id"), e.get("Trilinos git commit id"))
                        for e in (self.day(site, d) or {}).values()
                        if isinstance(e, dict) and e.get("Albany git commit id"))
        if not pairs:
            return {"albany": None, "trilinos": None, "source": "no commit ids that night"}
        (a, t), n = pairs.most_common(1)[0]
        return {"albany": a, "trilinos": t,
                "source": f"inferred from {n} other case(s) of the same night (this case has no commit ids)"}

    def series(self, site: str, case: str, timer: str, start: date, end: date) -> list[dict]:
        """Night-by-night values of one timer, with commits and pass status."""
        out = []
        for d, e in self.runs(site, case, start, end):
            out.append({"day": d.isoformat(), "value": self.value(site, e, timer), "passed": e.get("passed"),
                        **{k: v for k, v in self.commits(site, d, e).items()}})
        return out


def window(d: date, days: int) -> tuple[date, date]:
    return d - timedelta(days=days), d + timedelta(days=days)
