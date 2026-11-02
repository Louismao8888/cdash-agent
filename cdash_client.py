"""Minimal client for the CDash GraphQL API (https://my.cdash.org/graphql).

Public projects need no authentication. All queries here are read-only.
"""

from __future__ import annotations

import time
from datetime import datetime, timezone
from typing import Any, Iterator

import requests

CDASH_URL = "https://my.cdash.org"


class CDashError(RuntimeError):
    pass


def cdash_time(value: str | None) -> datetime | None:
    """Parse a GraphQL timestamp into a correct, timezone-aware datetime.

    my.cdash.org returns UTC wall-clock times labelled with the server's offset
    (e.g. "2026-10-07T09:01:31-04:00" for a build that started 09:01:31 UTC; verified against
    the epoch in api/v1/index.php and against CTest's own "Start testing: 03:01 MDT").
    So the digits are UTC and the offset must be discarded.
    """
    if not value:
        return None
    return datetime.fromisoformat(value).replace(tzinfo=timezone.utc)


class CDashClient:
    def __init__(self, base_url: str = CDASH_URL, timeout: float = 180.0, retries: int = 3):
        self.base_url = base_url.rstrip("/")
        self.graphql_url = self.base_url + "/graphql"
        self.timeout = timeout
        self.retries = retries
        self.session = requests.Session()
        self.session.headers["User-Agent"] = "cdash-perf-agent/0.1"

    def query(self, query: str, variables: dict[str, Any] | None = None) -> dict[str, Any]:
        last_exc: Exception | None = None
        for attempt in range(self.retries):
            try:
                resp = self.session.post(
                    self.graphql_url,
                    json={"query": query, "variables": variables or {}},
                    timeout=self.timeout,
                )
                if resp.status_code >= 500 or resp.status_code == 429:
                    raise CDashError(f"HTTP {resp.status_code} from CDash")
                resp.raise_for_status()
                payload = resp.json()
            except (requests.ConnectionError, requests.Timeout, CDashError, ValueError) as exc:
                last_exc = exc
                time.sleep(2**attempt)
                continue
            if payload.get("errors"):
                msgs = "; ".join(e.get("message", "?") for e in payload["errors"])
                raise CDashError(f"GraphQL error: {msgs}")
            return payload["data"]
        raise CDashError(f"CDash request failed after {self.retries} attempts: {last_exc}")

    def paginate(self, query: str, variables: dict[str, Any], path: list[str]) -> Iterator[dict[str, Any]]:
        """Yield nodes of a Relay connection. `query` must accept an `$after: String` variable."""
        after = None
        while True:
            data = self.query(query, {**variables, "after": after})
            conn = data
            for key in path:
                conn = conn[key] if conn is not None else None
            if conn is None:
                return
            for edge in conn["edges"]:
                yield edge["node"]
            page = conn["pageInfo"]
            if not page["hasNextPage"]:
                return
            after = page["endCursor"]

    # ---- high-level queries -------------------------------------------------

    def get_project(self, project_id: str) -> dict[str, Any]:
        return self.query(PROJECT_QUERY, {"id": project_id})["project"]

    def iter_builds(self, project_id: str, start_iso: str, end_iso: str) -> Iterator[dict[str, Any]]:
        return self.paginate(
            BUILDS_QUERY, {"project": project_id, "start": start_iso, "end": end_iso}, ["project", "builds"]
        )

    def iter_build_tests(self, build_id: str, page_size: int = 50) -> Iterator[dict[str, Any]]:
        return self.paginate(BUILD_TESTS_QUERY, {"build": build_id, "first": page_size}, ["build", "tests"])

    def get_build_extras(self, build_id: str, max_errors: int = 20, max_warnings: int = 5) -> dict[str, Any]:
        return self.query(BUILD_EXTRAS_QUERY,
                          {"build": build_id, "maxErrors": max_errors, "maxWarnings": max_warnings})["build"]

    def get_build_errors(self, build_id: str, first: int = 50) -> list[dict[str, Any]]:
        """Compile errors (type ERROR only) of one build. Raises CDashError if the build does not exist."""
        build = self.query(BUILD_ERRORS_QUERY, {"build": build_id, "first": first})["build"]
        if build is None:
            raise CDashError(f"CDash has no build {build_id}")
        return [e["node"] for e in build["buildErrors"]["edges"]]

    def get_site(self, site_id: str) -> dict[str, Any]:
        return self.query(SITE_QUERY, {"id": site_id})["site"]

    def get_test_history(
        self, project_id: str, build_name: str, test_name: str, start_iso: str, end_iso: str
    ) -> list[dict[str, Any]]:
        return list(
            self.paginate(
                TEST_HISTORY_QUERY,
                {"project": project_id, "build": build_name, "test": test_name, "start": start_iso, "end": end_iso},
                ["project", "builds"],
            )
        )


PROJECT_QUERY = """
query($id: ID) {
  project(id: $id) { id name nightlyTime autoRemoveTimeFrame vcsUrl
    repositories(first: 10) { edges { node { url branch } } } }
}"""

BUILDS_QUERY = """
query($project: ID, $start: DateTimeTz, $end: DateTimeTz, $after: String) {
  project(id: $project) {
    builds(first: 50, after: $after,
           filters: {all: [{ge: {startTime: $start}}, {lt: {startTime: $end}}]}) {
      pageInfo { hasNextPage endCursor }
      edges { node {
        id name buildType stamp startTime endTime submissionTime generator
        operatingSystemName operatingSystemRelease operatingSystemPlatform operatingSystemVersion
        compilerName compilerVersion
        configureErrorsCount configureWarningsCount configureDuration
        buildErrorsCount buildWarningsCount buildDuration
        passedTestsCount failedTestsCount notRunTestsCount timeStatusFailedTestsCount testDuration
        site { id name }
        configure { command returnValue }
      } }
    }
  }
}"""

BUILD_TESTS_QUERY = """
query($build: ID, $first: Int!, $after: String) {
  build(id: $build) {
    tests(first: $first, after: $after) {
      pageInfo { hasNextPage endCursor }
      edges { node {
        id name status details runningTime meanRunningTime stdDevRunningTime timeStatusCategory
        startTime command path output
        testMeasurements { name type value }
        labels { edges { node { text } } }
      } }
    }
  }
}"""

# buildErrors holds errors AND warnings in submission order; unfiltered, the first 20 of a build with 50
# configure-time warnings are all warnings (seen on frontier MALI builds), so the two are fetched separately.
BUILD_EXTRAS_QUERY = """
query($build: ID, $maxErrors: Int!, $maxWarnings: Int!) {
  build(id: $build) {
    configure { log }
    notes(first: 20) { edges { node { name text } } }
    buildErrors(first: $maxErrors, filters: {eq: {type: ERROR}}) { edges { node {
      type sourceFile sourceLine targetName command stdOutput stdError exitCondition } } }
    buildWarnings: buildErrors(first: $maxWarnings, filters: {eq: {type: WARNING}}) { edges { node {
      type sourceFile sourceLine targetName command stdOutput stdError exitCondition } } }
  }
}"""

BUILD_ERRORS_QUERY = """
query($build: ID, $first: Int!) {
  build(id: $build) {
    buildErrors(first: $first, filters: {eq: {type: ERROR}}) { edges { node {
      type sourceFile sourceLine targetName command stdOutput stdError exitCondition } } }
  }
}"""

SITE_QUERY = """
query($id: ID) {
  site(id: $id) { id name mostRecentInformation {
    processorVendor processorModelName numberLogicalCpus numberPhysicalCpus
    totalPhysicalMemory processorClockFrequency description } }
}"""

TEST_HISTORY_QUERY = """
query($project: ID, $build: String, $test: String, $start: DateTimeTz, $end: DateTimeTz, $after: String) {
  project(id: $project) {
    builds(first: 50, after: $after,
           filters: {all: [{eq: {name: $build}}, {ge: {startTime: $start}}, {lt: {startTime: $end}}]}) {
      pageInfo { hasNextPage endCursor }
      edges { node {
        id startTime site { name }
        tests(first: 1, filters: {eq: {name: $test}}) { edges { node {
          id status details runningTime meanRunningTime stdDevRunningTime timeStatusCategory output } } }
      } }
    }
  }
}"""
