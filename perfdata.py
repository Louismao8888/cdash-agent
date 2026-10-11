"""Full CTest logs of the nightly performance tests from github.com/sandialabs/ali-perf-data.

CDash truncates the output of PASSED tests to 1024 bytes, so for AlbanyPerfTests builds the computed
response value of the last passing run is not on CDash. The perf machines also push the complete log
(ali/<machine>_data/LastTest_<stamp>.log.bz2, named after the CTest stamp, e.g. 20261007-0100) to
ali-perf-data, which has it. A value is only used when the log's Albany/Trilinos commits match the CDash
run, so a wrong file can never be silently used.
"""

from __future__ import annotations

import bz2
import re
from collections import OrderedDict

import failparse
from history import Run
from repos import LocalRepo, same_commit

SITE_DIRS = {
    "blake.sandia.gov": "blake_nightly_data",
    "pm-gpu": "pm_cuda_data",
    "pm-cpu": "pm_serial_data",
    "frontier": "frontier_data",
    "weaver": "weaver_nightly_data",
}


class PerfData:
    def __init__(self, repo: LocalRepo):
        self.repo = repo
        self._logs: OrderedDict[str, str | None] = OrderedDict()

    def log_path(self, site: str, stamp: str | None) -> str | None:
        d = SITE_DIRS.get(site)
        if not d or not stamp or not re.match(r"\d{8}-\d{4}", stamp):
            return None
        return f"ali/{d}/LastTest_{stamp[:13]}.log.bz2"

    def _ref(self) -> str:
        return f"refs/heads/{self.repo.spec.branch}"

    def lasttest(self, site: str, stamp: str | None) -> str | None:
        path = self.log_path(site, stamp)
        if not path:
            return None
        if path in self._logs:
            return self._logs[path]
        self.repo.ensure()
        data = self.repo.show_bytes(self._ref(), path)
        if data is None and self.repo.fetch(max_age_s=600):
            data = self.repo.show_bytes(self._ref(), path)
        text = bz2.decompress(data).decode("utf-8", "replace") if data else None
        self._logs[path] = text
        while len(self._logs) > 4:
            self._logs.popitem(last=False)
        return text

    @staticmethod
    def section(log: str, test_name: str) -> str | None:
        start = re.search(rf"^\d+/\d+ Testing: {re.escape(test_name)}\s*$", log, re.M)
        if not start:
            return None
        end = re.search(rf'^"{re.escape(test_name)}" end time:.*$', log[start.end():], re.M)
        return log[start.start(): start.end() + (end.end() if end else len(log))]

    def run_values(self, run: Run) -> dict:
        """Response values and comparisons for one CDash run, read from its full log in ali-perf-data.
        Returns {"ok": False, "reason": ...} when the log is missing or does not match the run."""
        path = self.log_path(run.key.site, run.stamp)
        if not path:
            return {"ok": False, "reason": f"no ali-perf-data directory for site {run.key.site}"}
        log = self.lasttest(run.key.site, run.stamp)
        if log is None:
            return {"ok": False, "reason": f"{path} is not in ali-perf-data"}
        sec = self.section(log, run.key.test)
        if sec is None:
            return {"ok": False, "reason": f"{run.key.test} not in {path}"}
        banner = failparse.banner_versions(sec)
        if not (same_commit(banner.get("albany_commit"), run.albany) and
                same_commit(banner.get("trilinos_commit"), run.trilinos)):
            return {"ok": False, "reason": f"commits in {path} ({banner}) do not match the CDash run "
                                           f"(albany {run.albany}, trilinos {run.trilinos})"}
        passed = bool(re.search(r"^Test Passed\.", sec, re.M))
        if passed != (run.status == "PASSED"):
            return {"ok": False, "reason": f"status in {path} differs from CDash ({run.status})"}
        return {"ok": True, "source": f"ali-perf-data {path}", "passed": passed,
                "responses": failparse.parse_responses(sec),
                "comparisons": [c.to_dict() for c in failparse.parse_comparisons(sec)]}
