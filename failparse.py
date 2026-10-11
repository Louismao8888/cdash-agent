"""Deterministic parsing of Albany CTest outputs and configure logs (no LLM).

- Regression comparisons. Albany prints one line per *failed* comparison
  (src/Albany_RegressionTests.cpp, RegressionTests::scaledCompare):
      "<label>: <computed> != <expected> (rel <relTol> abs <absTol>)"
  with label "Response Test N", "Sensitivity (r,p), Test i,j", "Piro Analysis Test N" or
  "Piro Analysis Test Two Norm". A comparison fails iff |a-b| > relTol*(|a|+|b|)/2 AND |a-b| > absTol.
  Totals follow as "Number of Comparisons Attempted: N" / "Number of Failed Comparisons: N".
- Response values printed by Main_Solve ("Response 0: Solution Average\\n\\n   -0.686230941085"),
  which gives the computed value of a *passing* run when its output is not truncated.
- Code versions from the Albany startup banner and from configure logs.
- classify(): failure kind with the evidence line, checked in a fixed priority order.
"""

from __future__ import annotations

import math
import re
from dataclasses import asdict, dataclass

PARSER_VERSION = 2

_NUM = r"[-+]?(?:\d+\.?\d*(?:[eE][-+]?\d+)?|\.\d+(?:[eE][-+]?\d+)?|nan|inf|-nan)"
COMPARISON_RE = re.compile(
    r"^\s*(?P<label>Response Test (?P<resp>\d+)"
    r"|Sensitivity \((?P<sresp>\d+),(?P<sparam>\d+)\), Test (?P<si>\d+),(?P<sj>\d+)"
    r"|Piro Analysis Test(?: (?P<piro>\d+)| Two Norm)): "
    rf"(?P<computed>{_NUM}) != (?P<expected>{_NUM}) \(rel (?P<rel>{_NUM}) abs (?P<abs>{_NUM})\)\s*$",
    re.M | re.I,
)
ATTEMPTED_RE = re.compile(r"Number of Comparisons Attempted:\s*(\d+)")
FAILED_RE = re.compile(r"Number of Failed Comparisons:\s*(\d+)")
RESPONSE_RE = re.compile(rf"^Response (\d+): (.+?)\s*\n\s*\n\s*({_NUM})\s*$", re.M)

BANNER_PATTERNS = {
    "trilinos_commit": re.compile(r"Trilinos git commit id\s*-+\s*([0-9a-f]{7,40})"),
    "albany_commit": re.compile(r"Albany git commit id\s*-+\s*([0-9a-f]{7,40})"),
    "albany_branch": re.compile(r"Albany git branch\s*-+\s*(\S+)"),
}
CONFIGURE_PATTERNS = {
    "albany_commit": re.compile(r"ALBANY_GIT_COMMIT_ID\s*=\s*([0-9a-f]{7,40})"),
    "trilinos_commit": re.compile(r"Trilinos_GIT_COMMIT_ID:\s*([0-9a-f]{7,40})"),
}
# Trilinos' own configure log: "*** Base Git Repo: Trilinos\n<sha> [<date>] <email>\n<subject>"
TRILINOS_REPO_VERSION_RE = re.compile(r"\*\*\* Base Git Repo: Trilinos\s*\n([0-9a-f]{7,40}) \[([^\]]+)\]")
TRILINOS_CURRENT_SHA_RE = re.compile(r"Current Git SHA:\s*([0-9a-f]{7,40})")


def _num(s: str) -> float:
    try:
        return float(s)
    except ValueError:
        return math.nan


@dataclass
class Comparison:
    label: str
    kind: str                 # response | sensitivity | piro
    response: int | None      # response index (None for Piro analysis tests)
    index: str | None         # "i,j" for sensitivities, "N" or "two_norm" for Piro tests
    computed: float
    expected: float
    rel_tol: float
    abs_tol: float
    abs_diff: float
    rel_diff: float           # |a-b| / ((|a|+|b|)/2), the measure Albany compares with rel_tol
    abs_excess: float         # abs_diff / abs_tol   (>1 means the absolute check failed)
    rel_excess: float         # rel_diff / rel_tol   (>1 means the relative check failed)
    computed_text: str        # the numbers exactly as printed, for rebless later
    expected_text: str
    line: str

    def to_dict(self) -> dict:
        return asdict(self)

    def short(self) -> str:
        return (f"{self.label}: computed {self.computed_text} vs expected {self.expected_text} | "
                f"|d|={self.abs_diff:.3g} ({_x(self.abs_excess)} abs tol {self.abs_tol:g}), "
                f"rel={self.rel_diff:.3g} ({_x(self.rel_excess)} rel tol {self.rel_tol:g})")


def _x(v: float) -> str:
    return "inf x" if math.isinf(v) else ("nan x" if math.isnan(v) else f"{v:.3g}x")


def _ratio(a: float, b: float) -> float:
    if b == 0:
        return math.inf if a > 0 else 0.0
    return a / b


def parse_comparisons(output: str) -> list[Comparison]:
    out = []
    for m in COMPARISON_RE.finditer(output or ""):
        a, e = _num(m["computed"]), _num(m["expected"])
        rel, abs_ = abs(_num(m["rel"])), abs(_num(m["abs"]))
        d = abs(a - e)
        avg = 0.5 * (abs(a) + abs(e))
        rel_diff = _ratio(d, avg) if avg else (0.0 if d == 0 else math.inf)
        if m["resp"] is not None:
            kind, resp, idx = "response", int(m["resp"]), None
        elif m["sresp"] is not None:
            kind, resp, idx = "sensitivity", int(m["sresp"]), f"{m['si']},{m['sj']}"
        else:
            kind, resp, idx = "piro", None, (m["piro"] if m["piro"] is not None else "two_norm")
        out.append(Comparison(
            label=m["label"], kind=kind, response=resp, index=idx, computed=a, expected=e,
            rel_tol=rel, abs_tol=abs_, abs_diff=d, rel_diff=rel_diff,
            abs_excess=_ratio(d, abs_), rel_excess=_ratio(rel_diff, rel),
            computed_text=m["computed"], expected_text=m["expected"], line=m.group(0).strip(),
        ))
    return out


def comparison_counts(output: str) -> tuple[int | None, int | None]:
    """(attempted, failed) from the last summary lines, or (None, None) if the test printed none."""
    att = ATTEMPTED_RE.findall(output or "")
    fail = FAILED_RE.findall(output or "")
    return (int(att[-1]) if att else None, int(fail[-1]) if fail else None)


def parse_responses(output: str) -> dict[int, dict]:
    """Response values printed after the solve: {index: {"name": ..., "value": float, "text": ...}}."""
    found = {}
    for m in RESPONSE_RE.finditer(output or ""):
        found[int(m.group(1))] = {"name": m.group(2).strip(), "value": _num(m.group(3)), "text": m.group(3)}
    return found


def banner_versions(output: str) -> dict[str, str]:
    found = {}
    for key, pat in BANNER_PATTERNS.items():
        m = pat.search(output or "")
        if m:
            found[key] = m.group(1)
    return found


def configure_versions(log: str) -> dict[str, str]:
    found = {}
    for key, pat in CONFIGURE_PATTERNS.items():
        m = pat.search(log or "")
        if m:
            found[key] = m.group(1)
    if "trilinos_commit" not in found:
        m = TRILINOS_REPO_VERSION_RE.search(log or "") or TRILINOS_CURRENT_SHA_RE.search(log or "")
        if m:
            found["trilinos_commit"] = m.group(1)
    return found


# ---- failure kinds ---------------------------------------------------------------

KIND_HELP = {
    "numerical": "regression comparison failed (computed value outside tolerance of the expected value)",
    "timeout": "test hit its CTest/scheduler time limit",
    "build_broken": "build had compile errors, so the executable is missing",
    "missing_input": "an input/mesh file could not be opened",
    "gpu_fault": "GPU memory fault / illegal memory access",
    "oom": "killed, likely out of memory",
    "kokkos_error": "Kokkos runtime error (e.g. inaccessible memory space)",
    "exception": "C++/Teuchos exception thrown",
    "assertion": "assertion failed",
    "crash": "segfault / abort / core dump",
    "not_converged": "nonlinear or linear solver did not converge",
    "terminated": "terminated by a signal (SIGTERM, exit 143): usually the scheduler or a job time limit",
    "launch_env": "executable or environment could not be launched (no build errors)",
    "other": "no known pattern; read the output",
}

# (kind, regex), checked in this order after the numerical / timeout / build checks.
_PATTERNS = [
    ("missing_input", re.compile(r"Could not open file|exi_check_file_type|Unable to open (?:input )?file|"
                                 r"cannot open file", re.I)),
    ("gpu_fault", re.compile(r"Memory access fault by GPU|illegal memory access|CUDA error|hipError|"
                             r"HIP error", re.I)),
    ("oom", re.compile(r"\bsignal 9\b|\bKilled\b|oom[-_ ]kill|Out of memory|out-of-memory|std::bad_alloc", re.I)),
    ("kokkos_error", re.compile(r"Kokkos::View ERROR|Kokkos ERROR|Kokkos::abort", re.I)),
    ("exception", re.compile(r"Throw test that evaluated to true|Teuchos::Exceptions|terminate called after "
                             r"throwing|std::exception|what\(\):", re.I)),
    ("assertion", re.compile(r"Assertion .* failed|assertion failed", re.I)),
    ("crash", re.compile(r"Segmentation fault|signal 11\b|SIGSEGV|Aborted \(core dumped\)|core dumped|"
                         r"signal 6\b|SIGABRT|Bus error", re.I)),
    ("terminated", re.compile(r"\bsignal 15\b|SIGTERM|CANCELLED AT .* DUE TO|DUE TO TIME LIMIT", re.I)),
    ("not_converged", re.compile(r"not converge|failed to converge|Nonlinear solver failed|"
                                 r"Convergence Failure|Solve Failed", re.I)),
    ("launch_env", re.compile(r"could not access or\s+execute|unable to launch|command not found|"
                              r"cannot execute|No such file or directory", re.I)),
]
_EXEC_MISSING = re.compile(r"could not access or\s+execute|unable to launch|No such file or directory|"
                           r"command not found|cannot execute|ModuleNotFoundError|ImportError|"
                           r"cannot open shared object file", re.I)


def _evidence(rx: re.Pattern, text: str) -> str:
    m = rx.search(text)
    if not m:
        return ""
    start = text.rfind("\n", 0, m.start()) + 1
    end = text.find("\n", m.end())
    return text[start: end if end != -1 else None].strip()[:240]


def classify(test: dict, output: str, build: dict | None = None,
             comparisons: list[Comparison] | None = None) -> tuple[str | None, str]:
    """Failure kind and the output line that justifies it. Returns (None, "") for non-FAILED tests:
    a PASSED test may legitimately print '!=' lines (WILL_FAIL tests such as
    corePDEs_SteadyHeat2D_RegressFail)."""
    if test.get("status") != "FAILED":
        return None, ""
    output = output or ""
    comps = comparisons if comparisons is not None else parse_comparisons(output)
    if comps:
        return "numerical", comps[0].line
    details = test.get("details") or ""
    if "Timeout" in details:
        return "timeout", details
    if build and (build.get("build_errors") or 0) > 0 and _EXEC_MISSING.search(output):
        return "build_broken", f"build {build.get('id')} has {build['build_errors']} build errors; " + \
            _evidence(_EXEC_MISSING, output)
    for kind, rx in _PATTERNS:
        ev = _evidence(rx, output)
        if ev:
            return kind, ev
    exit_value = (test.get("measurements") or {}).get("Exit Value")
    if exit_value == "143":
        return "terminated", "exit value 143 (SIGTERM)"
    return "other", f"exit value {exit_value}" if exit_value else "no recognised pattern"
