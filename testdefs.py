"""Where a CDash test is defined and what reference ("Test Value") it compares against. Read-only.

- AlbanyPerfTests-* builds run sandialabs/ali-perf-tests; the yaml is perf_tests/<case>/<input>.yaml.
  The nightly script `git pull`s ali-perf-tests just before running, so the revision used by a run is the
  last commit on master before the build started.
- Albany-* builds run Albany's own tests; the yaml is tests/<dir>/<input> at the Albany commit of the run,
  where <dir> is the CTest working directory CDash reports (test.path) and <input> the file named on the
  command line. If CMake renamed it (configure_file(SRC DEST)), the source name is read from CMakeLists.txt.

The regression block is parsed line by line (not with a YAML library) so that later edits can change
exactly one line and keep comments and formatting.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field

from history import Run
from repos import LocalRepo, Repos

INPUT_RE = re.compile(r"([\w.+-]+\.(?:yaml|yml|xml))\b")
CONFIGURE_FILE_RE = re.compile(
    r"configure_file\s*\(\s*\$\{CMAKE_CURRENT_SOURCE_DIR\}/([\w.+/-]+)\s+\$\{CMAKE_CURRENT_BINARY_DIR\}/([\w.+/-]+)",
    re.I)


@dataclass
class RegressionEntry:
    response: int | None     # response index (None for Piro analysis values)
    kind: str                # response | sensitivity | piro
    key: str                 # "Test Value", "Test Values", "Piro Analysis Test Values"
    value_text: str
    line: int                # 1-based line number of the value
    parameter: int | None = None
    rel_tol: str | None = None
    abs_tol: str | None = None


@dataclass
class TestDefinition:
    repo: str
    rev: str
    path: str
    method: str
    entries: list[RegressionEntry] = field(default_factory=list)
    shared_with: list[str] = field(default_factory=list)  # other "test @ site" runs using the same file
    note: str = ""

    def to_dict(self) -> dict:
        return asdict(self)

    def entry(self, response: int | None, kind: str = "response", parameter: int | None = None):
        for e in self.entries:
            if e.kind == kind and e.response == response and (parameter is None or e.parameter == parameter):
                return e
        return None


def _indent(line: str) -> int:
    return len(line) - len(line.lstrip(" "))


def parse_regression_yaml(text: str) -> list[RegressionEntry]:
    lines = text.splitlines()
    out: list[RegressionEntry] = []
    i = 0
    while i < len(lines):
        m = re.match(r"^(\s*)Regression For Response (\d+):\s*(#.*)?$", lines[i])
        if not m:
            i += 1
            continue
        base, resp = len(m.group(1)), int(m.group(2))
        j = i + 1
        rel = abs_ = None
        block_entries: list[RegressionEntry] = []
        sens_param, sens_indent = None, None
        while j < len(lines) and (not lines[j].strip() or _indent(lines[j]) > base):
            ln = lines[j]
            ind = _indent(ln)
            if sens_param is not None and ln.strip() and ind <= sens_indent:
                sens_param = None
            if (mm := re.match(r"^\s*Sensitivity For Parameter (\d+):\s*$", ln)):
                sens_param, sens_indent = int(mm.group(1)), ind
            elif (mm := re.match(r"^\s*(Test Values?|Piro Analysis Test Values):\s*(\S.*?)\s*(#.*)?$", ln)):
                key = mm.group(1)
                kind = "piro" if key.startswith("Piro") else ("sensitivity" if sens_param is not None else "response")
                block_entries.append(RegressionEntry(resp if kind != "piro" else None, kind, key, mm.group(2),
                                                     j + 1, sens_param if kind == "sensitivity" else None))
            elif (mm := re.match(r"^\s*Relative Tolerance:\s*(\S+)", ln)) and sens_param is None:
                rel = mm.group(1)
            elif (mm := re.match(r"^\s*Absolute Tolerance:\s*(\S+)", ln)) and sens_param is None:
                abs_ = mm.group(1)
            j += 1
        for e in block_entries:
            e.rel_tol, e.abs_tol = rel, abs_
        out += block_entries
        i = j
    return out


def parse_regression_xml(text: str) -> list[RegressionEntry]:
    out = []
    for m in re.finditer(r'<ParameterList name="Regression For Response (\d+)">(.*?)</ParameterList>', text, re.S):
        resp = int(m.group(1))
        block = m.group(2)
        rel = re.search(r'name="Relative Tolerance"[^>]*value="([^"]+)"', block)
        ab = re.search(r'name="Absolute Tolerance"[^>]*value="([^"]+)"', block)
        for v in re.finditer(r'<Parameter name="Test Value" type="double" value="([^"]+)"', block):
            line = text.count("\n", 0, m.start(2) + v.start()) + 1
            out.append(RegressionEntry(resp, "response", "Test Value", v.group(1), line, None,
                                       rel.group(1) if rel else None, ab.group(1) if ab else None))
    return out


def parse_regression(path: str, text: str) -> list[RegressionEntry]:
    return parse_regression_xml(text) if path.endswith(".xml") else parse_regression_yaml(text)


def _input_name(command: str | None) -> str | None:
    if not command:
        return None
    names = [n for n in INPUT_RE.findall(command) if not n.startswith(("albany_input",))] or INPUT_RE.findall(command)
    return names[0] if names else None


def _rel_dir(path: str | None) -> str | None:
    if not path:
        return None
    p = path.strip()
    return p[2:] if p.startswith("./") else p


def locate(run: Run, repos: Repos) -> TestDefinition | None:
    """Find the file defining `run` and parse its regression block. None when the build type is unknown
    (MALI, compass, Trilinos) or the file cannot be found."""
    build = run.key.build
    rel_dir, name = _rel_dir(run.path), _input_name(run.command)
    if build.startswith("AlbanyPerfTests"):
        repo: LocalRepo = repos["ali-perf-tests"].ensure()
        rev = repo.rev_before(run.build_start) if run.build_start else None
        repo_name, method = "ali-perf-tests", "ali-perf-tests master before the run started"
    elif build.startswith("Albany"):
        repo = repos["albany"].ensure()
        rev = repo.rev(run.albany) if run.albany else None
        repo_name, method = "albany", f"Albany commit of the run ({run.albany})"
    else:
        return None
    if not rev or not rel_dir or not name:
        return None

    path = f"{rel_dir}/{name}"
    text = repo.show(rev, path)
    if text is None:
        cmake = repo.show(rev, f"{rel_dir}/CMakeLists.txt") or ""
        for src, dest in CONFIGURE_FILE_RE.findall(cmake):
            if dest.split("/")[-1] == name:
                path = f"{rel_dir}/{src}"
                text = repo.show(rev, path)
                method += f"; CMake configure_file {src} -> {dest}"
                break
    if text is None:
        return TestDefinition(repo_name, rev, path, method, note=f"{path} not found at {rev[:11]}")
    entries = parse_regression(path, text)
    note = "" if entries else "file has no 'Regression For Response' block"
    if "@" in text and re.search(r"@\w+@", text):
        note += " (template: CMake substitutes @VARS@ at configure time)"
    return TestDefinition(repo_name, rev, path, method, entries, note=note.strip())


def shared_runs(run: Run, runs_by_day: list[dict]) -> list[Run]:
    """Runs of other tests (any site) on the given days that use the same input file from the same directory."""
    name, rel_dir = _input_name(run.command), _rel_dir(run.path)
    if not name or not rel_dir:
        return []
    out = {}
    for runs in runs_by_day:
        for r in runs.values():
            if r.key == run.key or r.key.build.startswith("AlbanyPerfTests") != run.key.build.startswith(
                    "AlbanyPerfTests"):
                continue
            if _rel_dir(r.path) == rel_dir and _input_name(r.command) == name:
                out[r.key] = r
    return [out[k] for k in sorted(out)]


def shared_users(run: Run, runs_by_day: list[dict]) -> list[str]:
    """Other tests (any site) on the given days that run the same input file from the same directory."""
    name, rel_dir = _input_name(run.command), _rel_dir(run.path)
    if not name or not rel_dir:
        return []
    users = set()
    for runs in runs_by_day:
        for r in runs.values():
            if r.key == run.key or r.key.build.startswith("AlbanyPerfTests") != run.key.build.startswith(
                    "AlbanyPerfTests"):
                continue
            if _rel_dir(r.path) == rel_dir and _input_name(r.command) == name:
                users.add(f"{r.key.test} @ {r.key.site}")
    return sorted(users)
