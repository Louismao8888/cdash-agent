"""Evidence for an incident: what changed in each repository between the last passing and first failing
run, and which changes plausibly explain the failure. Deterministic; an LLM may judge it afterwards.

Per repository range (Albany, Trilinos; plus the ali-perf-tests time window for perf tests):
    commits (all and first-parent), grouped into PRs, files per PR, PR title/labels/body excerpt.
Signals per PR (no LLM):
    changes_test_values  the PR edits "Test Value" lines of regression tests: an intentional numerical change
    area_files           files in the code area the failing tests exercise (e.g. src/landIce for LandIce tests)
    source_files         non-test, non-doc, non-CI files (a CI-only PR cannot change results)
    enabled              (Trilinos) the PR touches a package that Albany's Trilinos build enables
    keywords             title/body mention regression values, bug fixes, numerical changes ...
Cross-checks:
    the failing test's own definition file (did a commit in range touch it? does its Test Value equal the
    expected value CDash printed?), and the stability of the computed values on later days.
"""

from __future__ import annotations

import re
from datetime import date

import testdefs
from history import DayStore, Run
from regress import range_key
from repos import Commit, GitError, Repos, same_commit

INVESTIGATE_VERSION = 4   # bump when the evidence format/logic changes: invalidates cached investigations


def evidence_version() -> str:
    """Version of everything the triage evidence is derived from (parsing + investigation logic). Tool results,
    session summaries and conclusions produced under another version are marked stale."""
    import failparse

    return f"p{failparse.PARSER_VERSION}.i{INVESTIGATE_VERSION}"


MAX_PR_DETAILS = 8          # PRs fetched in full (title/body/labels/files) per range
MAX_FILES_PER_PR = 25
NON_SOURCE = re.compile(r"(^|/)(test|tests|unit-test|unit_tests|doc|docs|examples?|cmake|\.github|\.gitlab|"
                        r"scripts?|cdash|dashboards?)(/|$)|\.(md|txt|rst|yml|cfg)$|(^|/)CMakeLists\.txt$", re.I)
KEYWORDS = re.compile(r"regression|test value|rebless|gold|baseline|expected value|numerical|results? change|"
                      r"bug[- ]?fix|fix(es|ed)? (the )?(sign|bug)|stabiliz|tolerance|update(d)? tests?", re.I)


def _area_for(run: Run) -> list[str]:
    """Albany source directories the failing test exercises (path prefixes)."""
    name, path = run.key.test.lower(), (run.path or "").lower()
    if run.key.build.startswith("AlbanyPerfTests") or "landice" in name or "landice" in path:
        return ["src/landIce/", "src/disc/", "src/problems/", "src/evaluators/", "src/Albany_"]
    if "corepdes" in name or "corepdes" in path:
        return ["src/corePDEs/", "src/evaluators/", "src/problems/"]
    return ["src/"]


def _enabled_packages(ds: DayStore, d: date, site: str) -> set[str] | None:
    snap = ds.snapshot(d)
    if not snap:
        return None
    outputs = None
    for b in snap["builds"]:
        if b["site"] != site or not b["name"].startswith("Albany"):
            continue
        if outputs is None:
            outputs = ds.outputs(d)
        m = re.search(r"Trilinos_PACKAGE_LIST\s*=\s*(\S+)", outputs.get(f"configure:{b['id']}", ""))
        if m:
            return {p.lower() for p in m.group(1).split(";") if p}
    return None


def _trilinos_package(path: str) -> str | None:
    m = re.match(r"packages/([^/]+)/", path)
    return m.group(1).lower() if m else None


_QUOTED = re.compile(r"[\'\u2018]([A-Za-z_][\w:<>,]*)[\'\u2019]")
_SRCFILE = re.compile(r"([\w.+-]+\.(?:hpp|hh|h|cpp|cc|cxx|inl|cmake))\b")
_COMMON = {"int", "double", "char", "void", "bool", "auto", "const", "this", "struct", "class", "operator", "std",
           "size_t", "Device", "Kokkos", "Serial", "HostSpace"}


def _build_errors(ds: DayStore, inc: dict, limit: int = 6) -> dict:
    """Compile errors of the first failing build, and the identifiers/files they name (for matching PR diffs)."""
    ff = inc["transitions"][0]["first_fail"]
    b = ds.build(date.fromisoformat(ff["day"]), ff["build_id"])
    if not b or not b.get("build_errors"):
        return {}
    samples = b.get("build_error_samples") or []
    errors, idents, files = [], set(), set()
    for e in samples:
        text = (e.get("stdError") or "") + "\n" + (e.get("stdOutput") or "")
        for line in text.splitlines():
            if " error: " in line or " note: " in line:
                idents.update(t.split("::")[-1] for t in _QUOTED.findall(line))
                idents.update(t for t in _QUOTED.findall(line) if "::" in t)
                files.update(_SRCFILE.findall(line))
        if e.get("type") == "ERROR" and len(errors) < limit:
            first = next((ln for ln in (e.get("stdError") or e.get("stdOutput") or "").splitlines() if "error" in ln),
                         (e.get("stdError") or "")[:300])
            errors.append({"file": e.get("sourceFile"), "line": e.get("sourceLine"), "message": first.strip()[:300]})
    idents = {i for i in idents if len(i) > 3 and i not in _COMMON}
    return {"build_id": b["id"], "count": b["build_errors"], "errors": errors, "identifiers": sorted(idents),
            "files": sorted(files)}


def _pr_units(first_parent: list[Commit]) -> list[dict]:
    """Group the first-parent line of a range into PR units: a merge commit is one PR (its second-parent
    history is the PR); other commits are grouped by attributed PR number (rebase/squash merges) or stand alone."""
    units: dict[str, dict] = {}
    for c in first_parent:
        key = f"pr{c.prs[0]}" if c.prs else c.sha
        u = units.setdefault(key, {"pr": c.prs[0] if c.prs else None, "commits": [], "merge": None,
                                   "pr_source": c.pr_source})
        u["commits"].append(c)
        if c.is_merge:
            u["merge"] = c
    return list(units.values())


def _range_evidence(repos: Repos, name: str, base: str | None, head: str | None, area: list[str],
                    enabled: set[str] | None, use_api: bool, build_errors: dict | None = None,
                    perf: bool = False) -> dict:
    """`perf`: rank for a timing change (perfregress.py): edited regression Test Values are not a signal."""
    repo = repos[name]
    ev: dict = {"repo": name, "slug": repo.spec.slug, "from": base, "to": head}
    if not base or not head:
        ev["status"] = "unknown: commit id missing for one of the runs"
        return ev
    if same_commit(base, head):
        # No need to resolve (or fetch) the commits to know nothing changed.
        ev["status"] = "unchanged"
        return ev
    try:
        repo.ensure()
        b, h = repo.rev(base), repo.rev(head)
    except GitError as exc:
        ev["status"] = f"repository unavailable: {exc}"
        return ev
    if not b or not h:
        ev["status"] = f"commit not found in {repo.spec.slug} {repo.spec.branch}: {base if not b else head}"
        return ev
    if b == h:
        ev["status"] = "unchanged"
        return ev
    ev["from_full"], ev["to_full"] = b, h
    linear = repo.is_ancestor(b, h)
    if not linear:
        back = repo.count(h, b)
        ev["warning"] = (f"not a forward range: {base} is not an ancestor of {head} "
                         f"({back} commits of the older run are missing in the newer one; reverted or other branch)")
    commits = repo.log(b, h)
    first_parent = repo.log(b, h, first_parent=True)
    ev["n_commits"], ev["n_first_parent"] = len(commits), len(first_parent)
    repos.attribute_prs(name, first_parent[:200], use_api=use_api)
    if len(first_parent) > 200:
        ev["warning"] = (ev.get("warning", "") + f" only the newest 200 of {len(first_parent)} first-parent "
                         "commits were attributed to PRs").strip()
    units = _pr_units(first_parent)
    out_units = []
    for u in units:
        files: list[tuple[str, str]] = []
        if u["merge"] is not None and len(u["commits"]) == 1:
            files = repo.commit_files(u["merge"])
        else:
            seen = set()
            for c in u["commits"]:
                for st, p in repo.commit_files(c):
                    if p not in seen:
                        seen.add(p)
                        files.append((st, p))
        paths = [p for _, p in files]
        source = [p for p in paths if not NON_SOURCE.search(p)]
        sig = {"n_files": len(paths), "source_files": len(source)}
        if name == "albany":
            sig["area_files"] = sum(1 for p in source if any(p.startswith(a) for a in area))
            sig["test_files"] = sum(1 for p in paths if p.startswith("tests/"))
        if name == "trilinos":
            pkgs = sorted({pk for p in source if (pk := _trilinos_package(p))})
            sig["packages"] = pkgs
            if enabled is not None:
                sig["enabled"] = [pk for pk in pkgs if any(e.startswith(pk) or pk.startswith(e) for e in enabled)]
        if build_errors and build_errors.get("identifiers"):
            hit_files = sorted({p for p in paths if p.split("/")[-1] in build_errors["files"]})
            hit_ids: list[str] = []
            if source and len(source) <= 80:
                try:
                    first = u["commits"][-1]
                    diff = repo.diff(first.parents[0] if first.parents else b, u["commits"][0].sha, source, context=0)
                except (GitError, IndexError):
                    diff = ""
                changed = "\n".join(ln for ln in diff[:400000].splitlines() if ln[:1] in "+-")
                hit_ids = [i for i in build_errors["identifiers"] if re.search(rf"\b{re.escape(i)}\b", changed)]
            sig["matches_build_errors"] = {"files": hit_files, "identifiers": hit_ids}
        oldest = u["commits"][-1]
        unit = {"pr": u["pr"], "pr_source": u["pr_source"], "_all_paths": paths,
                "_base": oldest.parents[0] if oldest.parents else b, "_head": u["commits"][0].sha,
                "commits": [{"sha": c.short, "subject": c.subject, "author": c.author, "date": c.commit_date}
                            for c in u["commits"]],
                "files": files[:MAX_FILES_PER_PR], "n_files": len(files), "signals": sig}
        out_units.append(unit)

    # Regression reference values edited in this range (Albany tests live in the Albany repo).
    yaml_paths = [p for _, p in repo.changed_files(b, h) if p.endswith((".yaml", ".yml", ".xml"))]
    changed_values: dict[str, int] = {}
    if yaml_paths and len(yaml_paths) <= 200:
        try:
            diff = repo.diff(b, h, yaml_paths, context=0)
        except GitError:
            diff = ""
        current = None
        for line in diff.splitlines():
            if line.startswith("+++ b/"):
                current = line[6:]
            elif current and line.startswith("+") and re.search(r"Test Values?:|\"Test Value\"", line):
                changed_values[current] = changed_values.get(current, 0) + 1
    ev["test_value_changes"] = changed_values
    for unit in out_units:
        upaths = set(unit.pop("_all_paths"))
        unit["signals"]["changes_test_values"] = sorted(p for p in changed_values if p in upaths)

    # PR details for the most relevant units.
    for unit in out_units:
        unit["score"] = _score(name, unit, perf)
    out_units.sort(key=lambda u: -u["score"])
    for unit in out_units[:MAX_PR_DETAILS]:
        if unit["pr"] and use_api and not repos.offline and repos.api.token:
            try:
                pr = repos.pull(name, unit["pr"])
            except GitError:
                pr = None
            if pr:
                unit["title"], unit["labels"], unit["url"] = pr["title"], pr["labels"], pr["url"]
                unit["merged_at"], unit["author"] = pr["merged_at"], pr["author"]
                unit["body"] = _excerpt(pr["body"])
                kw = sorted({m.group(0).lower() for m in KEYWORDS.finditer(pr["title"] + "\n" + pr["body"])})
                unit["signals"]["keywords"] = kw
                unit["score"] = _score(name, unit, perf)
        if "title" not in unit:
            unit["title"] = unit["commits"][0]["subject"] if unit["commits"] else ""
            kw = sorted({m.group(0).lower() for c in unit["commits"] for m in KEYWORDS.finditer(c["subject"])})
            unit["signals"]["keywords"] = kw
            unit["score"] = _score(name, unit, perf)
    out_units.sort(key=lambda u: -u["score"])
    top = next((u for u in out_units if u["signals"].get("source_files", 0) > 0 and u["score"] > 0), None)
    if top is not None:
        top["diff_excerpt"] = _diff_excerpt(repo, name, top, area, enabled)
    for u in out_units:
        u.pop("_base", None)
        u.pop("_head", None)
    ev["units"] = out_units
    ev["status"] = "changed"
    return ev


def _diff_excerpt(repo, name: str, unit: dict, area: list[str], enabled: set[str] | None,
                  max_files: int = 4, per_file: int = 1300, total: int = 4500) -> dict:
    """The actual code change of the top suspect, so the evidence contains code and not only metadata.
    Files are chosen deterministically: source files in the tests' code area first (Albany: evaluators and
    problems before the rest), or in enabled Trilinos packages' src/ directories."""
    paths = [p for st, p in unit["files"] if not NON_SOURCE.search(p) and st != "D"]

    def rank(p: str) -> tuple:
        if name == "albany":
            in_area = any(p.startswith(a) for a in area)
            return (not in_area, "/evaluators/" not in p and "/problems/" not in p, p)
        pkg = _trilinos_package(p)
        on = enabled is None or (pkg and any(e.startswith(pkg) or pkg.startswith(e) for e in enabled))
        return (not on, "/src/" not in p, p)

    # Prefer implementation files with the most added code (not comments or deletions): that is where
    # behaviour changes; declarations and dead-code removal rank lower.
    diffs = {}
    for p in sorted(paths, key=rank)[:20]:
        try:
            diffs[p] = repo.diff(unit["_base"], unit["_head"], [p], context=2, ignore_space=True)
        except GitError:
            continue

    def added_code(d: str) -> int:
        return sum(1 for ln in d.splitlines() if ln.startswith("+") and not ln.startswith("+++")
                   and ln[1:].strip() and not ln[1:].strip().startswith(("//", "/*", "*", "#")))

    is_impl = lambda p: p.endswith(("_Def.hpp", ".cpp", ".cc", ".cxx"))  # noqa: E731
    chosen = sorted(diffs, key=lambda p: (rank(p)[0], not is_impl(p), -added_code(diffs[p]), p))[:max_files]
    parts, used = [], 0
    for p in chosen:
        d = diffs[p]
        lines = [ln for ln in d.splitlines() if not ln.startswith(("diff --git", "index "))]
        header = [ln for ln in lines[:2] if ln.startswith(("---", "+++"))]
        hunks, cur = [], None
        for ln in lines[len(header):]:
            if ln.startswith("@@"):
                cur = [ln]
                hunks.append(cur)
            elif cur is not None:
                cur.append(ln)
        # keep the hunks that add the most code, shown in file order
        order = sorted(range(len(hunks)), key=lambda i: -added_code("\n".join(hunks[i])))
        keep, size = set(), sum(len(h) + 1 for h in header)
        for i in order:
            n = sum(len(x) + 1 for x in hunks[i])
            if keep and size + n > per_file:
                continue
            keep.add(i)
            size += n
        body = "\n".join(header + [x for i in sorted(keep) for x in hunks[i]])
        if len(body) > per_file:
            body = body[:per_file]
        if len(keep) < len(hunks):
            body += f"\n... [{len(hunks) - len(keep)} more hunks in this file; show_diff for all]"
        if used + len(body) > total:
            break
        parts.append(body)
        used += len(body)
    return {"files": chosen[:len(parts)], "of_source_files": len(paths), "text": "\n".join(parts),
            "note": "whitespace-only changes ignored",
            "range": f"{unit['_base'][:11]}..{unit['_head'][:11]}", "base": unit["_base"], "head": unit["_head"],
            "source_paths": paths}


_GET_RE = re.compile(r'(?:get(?:<[^>]*>)?|isParameter)\s*\(\s*"([^"]+)"\s*(?:,\s*([^)]*))?\)')
_SET_RE = re.compile(r'set<[^>]*>\s*\(\s*"([^"]+)"\s*,\s*([^;]+?)\)\s*;')
_INTERNAL = re.compile(r"(Variable Name|Data Layout|Parameter Library|Cell Type|Side Name|Set Name|Layout|Name)$")


def _yaml_value(text: str, key: str) -> tuple[str, int] | None:
    m = re.search(rf"^\s*{re.escape(key)}:\s*(.*?)\s*(#.*)?$", text, re.M)
    return (m.group(1), text.count("\n", 0, m.start()) + 1) if m else None


def config_relevance(repo, dx: dict, inputs: dict[str, str]) -> list[dict]:
    """Which parameters the top suspect's changed code depends on, and their values in the failing tests' inputs.

    - parameters read on changed lines (get/isParameter) that a user can set (not internal field names);
    - parameters the changed code sets from an expression (set<T>("X", expr)), resolved one hop: an identifier in
      the expression assigned from params->get("Key", default) in the same directory at the new revision;
    - the time-integration setting (Number Of Time Derivatives), which switches transient code paths.
    `inputs` maps a test input path to its text. Returns rows {param, how, key, default, values}."""
    try:
        diff = repo.diff(dx["base"], dx["head"], dx["source_paths"][:40], context=0, ignore_space=True)[:400000]
    except GitError:
        return []
    added = [ln[1:] for ln in diff.splitlines() if ln[:1] == "+" and not ln.startswith("+++")]
    removed = [ln[1:] for ln in diff.splitlines() if ln[:1] == "-" and not ln.startswith("---")]
    rows: dict[str, dict] = {}
    # Values the new code passes to evaluators (set<T>("X", expr)) first: they explain evaluator-level reads.
    for ln in added:
        for m in _SET_RE.finditer(ln):
            name, expr = m.group(1), m.group(2).strip()
            if expr.startswith('"') or _INTERNAL.search(name) or re.fullmatch(r"\w+(\[\d+\])?(\s*\+\s*\"[^\"]*\")?", expr):
                continue
            rows.setdefault(name, {"param": name, "how": f"set by the new code to `{expr}`", "expr": expr})
    reads_new = {m.group(1): m.group(2) for ln in added for m in _GET_RE.finditer(ln)}
    reads_old = {m.group(1): m.group(2) for ln in removed for m in _GET_RE.finditer(ln)}
    for name, default in reads_new.items():
        if not _INTERNAL.search(name) and name not in rows:
            rows[name] = {"param": name, "how": "read by the new code", "key": name,
                          "default": (default or "").strip() or None}
    for name, default in reads_old.items():
        if not _INTERNAL.search(name) and name not in rows and name not in reads_new:
            rows[name] = {"param": name, "how": "no longer read (only on removed lines)", "key": name,
                          "default": (default or "").strip() or None}
    # one hop: identifiers in set-expressions assigned from params in the same directory
    dirs = sorted({p.rsplit("/", 1)[0] for p in dx["source_paths"] if "/" in p})
    files_text: dict[str, str] = {}
    for r in rows.values():
        if "expr" not in r:
            continue
        for ident in re.findall(r"(?:this->)?([A-Za-z_]\w*)", r["expr"]):
            if ident in ("true", "false", "this"):
                continue
            for d in dirs:
                if not files_text.get(d):
                    texts = []
                    try:
                        for f in repo.ls(dx["head"], d)[:60]:
                            if f.endswith((".cpp", ".hpp")) and f.count("/") == d.count("/") + 1:
                                texts.append(repo.show(dx["head"], f) or "")
                    except GitError:
                        pass
                    files_text[d] = "\n".join(texts)
                m = re.search(rf"\b{ident}\s*=\s*[^;]*?get(?:<[^>]*>)?\s*\(\s*\"([^\"]+)\"\s*(?:,\s*([^)]*))?\)",
                              files_text[d])
                if m:
                    r.update(key=m.group(1), default=(m.group(2) or "").strip() or None, via=ident)
                    break
            if r.get("key"):
                break
    rows["Number Of Time Derivatives"] = {"param": "Number Of Time Derivatives",
                                          "how": "time integration (0 = steady; transient code paths are inactive)",
                                          "key": "Number Of Time Derivatives"}
    out = []
    for r in rows.values():
        if not r.get("key"):
            r["values"] = "could not resolve to an input key"
        else:
            vals = {path: _yaml_value(text, r["key"]) for path, text in inputs.items()}
            r["values"] = {path.split("/")[-1]: (f"{v[0]} (line {v[1]})" if v else
                                                 f"not set (default {r.get('default') or 'unknown'})")
                           for path, v in vals.items()}
        out.append(r)
    return out


def _excerpt(text: str, n: int = 900) -> str:
    text = re.sub(r"<!--.*?-->", "", text or "", flags=re.S).strip()
    return text if len(text) <= n else text[:n] + " ..."


def _score(name: str, unit: dict, perf: bool = False) -> float:
    s = unit["signals"]
    score = 0.0
    if s.get("changes_test_values") and not perf:
        score += 4
    if name == "albany":
        score += min(s.get("area_files", 0), 5) * 0.6
    if name == "trilinos":
        if "enabled" in s:
            score += 2 * min(len(s["enabled"]), 2)
        elif s.get("packages"):
            score += 1
    m = s.get("matches_build_errors") or {}
    if m.get("files"):
        score += 5
    if m.get("identifiers"):
        score += 3
    if s.get("source_files", 0) == 0:
        score -= 3
    score += 0.5 * len(s.get("keywords", []))
    return round(score, 2)


def _perf_tests_window(repos: Repos, inc: dict, def_paths: set[str]) -> dict:
    w = inc["ranges"].get("ali-perf-tests")
    if not w:
        return {}
    repo = repos["ali-perf-tests"]
    out = {"repo": "ali-perf-tests", "from_time": w["from_time"], "to_time": w["to_time"]}
    try:
        b, h = repo.rev_before(w["from_time"]), repo.rev_before(w["to_time"])
    except GitError as exc:
        out["status"] = f"repository unavailable: {exc}"
        return out
    out["from"], out["to"] = b, h
    if not b or not h or b == h:
        out["status"] = "unchanged" if b == h else "unknown"
        return out
    commits = repo.log(b, h)
    repos.attribute_prs("ali-perf-tests", commits, use_api=False)
    files = repo.changed_files(b, h)
    out.update(status="changed", n_commits=len(commits),
               commits=[{"sha": c.short, "subject": c.subject, "date": c.commit_date, "author": c.author,
                         "prs": c.prs} for c in commits[:20]],
               n_files=len(files), files=files[:40],
               touches_failing_definitions=sorted(p for _, p in files if p in def_paths))
    if out["touches_failing_definitions"]:
        diff = repo.diff(b, h, out["touches_failing_definitions"], context=1)
        out["definition_diff"] = diff[:3000]
    out["note"] = ("time window: ali-perf-tests is `git pull`ed when the nightly perf run starts; its commit id "
                   "is not logged, so the revisions are the last master commits before each run's start time")
    return out


def investigate(inc: dict, ds: DayStore, repos: Repos, store=None, use_api: bool = True, refresh: bool = False,
                max_defs: int = 10) -> dict:
    ranges = inc["ranges"]
    first = inc["transitions"][0]
    ff = Run.from_dict(first["first_fail"])
    area = _area_for(ff)
    berr = _build_errors(ds, inc) if inc["kind"] == "build_broken" else {}
    rk = (f"v{INVESTIGATE_VERSION}|" + range_key({k: v for k, v in ranges.items() if k != "ali-perf-tests"})
          + f"|area:{','.join(area)}")
    if berr:
        rk += "|errors:" + ",".join(berr["identifiers"][:20] + berr["files"][:20])
    cached = store.get_investigation(rk) if (store and not refresh) else None
    if cached:
        code = cached
    else:
        enabled = _enabled_packages(ds, date.fromisoformat(ff.day), ff.key.site)
        code = {"albany": _range_evidence(repos, "albany", ranges["albany"]["from"], ranges["albany"]["to"], area,
                                          None, use_api, berr),
                "trilinos": _range_evidence(repos, "trilinos", ranges["trilinos"]["from"], ranges["trilinos"]["to"],
                                            area, enabled, use_api, berr),
                "trilinos_enabled_packages_known": enabled is not None}
        # Only complete evidence is cached: results built offline / without the GitHub API lack PR titles and
        # descriptions and must not be reused later by an online run.
        complete = use_api and not repos.offline and bool(repos.api.token)
        if store and complete and all(code[k].get("status") in ("changed", "unchanged") for k in ("albany", "trilinos")):
            store.put_investigation(rk, code)

    # Test definitions of the failing tests (where the expected values live) and consistency checks.
    defs, def_paths, inputs = [], set(), {}
    runs_today = ds.runs(date.fromisoformat(ff.day))
    for t in inc["transitions"][:max_defs]:
        run = Run.from_dict(t["first_fail"])
        try:
            td = testdefs.locate(run, repos)
        except GitError as exc:
            defs.append({"test": run.key.test, "error": str(exc)})
            continue
        if td is None:
            defs.append({"test": run.key.test, "error": "no definition file for this kind of build"})
            continue
        def_paths.add(td.path)
        if td.path not in inputs:
            inputs[td.path] = repos[td.repo].show(td.rev, td.path) or ""
        checks = []
        for c in run.comparisons:
            if c["kind"] not in ("response", "sensitivity"):
                continue
            e = td.entry(c["response"], c["kind"])
            if e is None:
                checks.append(f"{c['label']}: no matching Test Value in {td.path}")
                continue
            try:
                same = float(e.value_text) == float(c["expected_text"])
            except ValueError:
                same = False
            checks.append(f"{c['label']}: yaml line {e.line} Test Value {e.value_text} "
                          f"{'==' if same else '!='} expected printed by the test {c['expected_text']}")
        defs.append({"test": run.key.test, "site": run.key.site, "repo": td.repo, "rev": td.rev[:11],
                     "path": td.path, "how": td.method, "checks": checks, "note": td.note,
                     "shared_with": testdefs.shared_users(run, [runs_today]),
                     "shared_runs": [{"test": r.key.test, "site": r.key.site, "status": r.status, "day": r.day,
                                      "albany": r.albany, "trilinos": r.trilinos}
                                     for r in testdefs.shared_runs(run, [runs_today])],
                     "albany": run.albany})
        for name in ("albany",):
            ev = code[name]
            for u in ev.get("units", []):
                if td.repo == name and any(p == td.path for _, p in u["files"]):
                    u["signals"].setdefault("touches_failing_definitions", []).append(td.path)

    config = []
    top = next((u for u in code["albany"].get("units", []) if u.get("diff_excerpt")), None)
    if top and inputs and inc["kind"] == "numerical":
        config = config_relevance(repos["albany"], top["diff_excerpt"], inputs)
    evidence = {"incident": inc["id"], "title": inc["title"], "kind": inc["kind"], "site": inc["site"],
                "build": inc["build"], "n_tests": inc["n_tests"], "code_changed": inc["code_changed"],
                "code": code, "perf_tests": _perf_tests_window(repos, inc, def_paths), "definitions": defs,
                "build_errors": berr, "config": config,
                "stability": first.get("stability", {}), "config_changes": first.get("config_changes", []),
                "stability_tests": [{"test": t["key"][-1] if t.get("key") else "?", **(t.get("stability") or {})}
                                    for t in inc["transitions"]]}
    evidence["summary"] = summarize(evidence)
    return evidence


def summarize(ev: dict) -> list[str]:
    """Deterministic findings, phrased as facts with their basis. The LLM writes the explanation."""
    out = []
    if ev["code_changed"] is False:
        pt = ev.get("perf_tests") or {}
        if pt.get("status") == "changed":
            out.append("Neither Albany nor Trilinos changed between the last passing and first failing run, but "
                       f"ali-perf-tests did ({pt['n_commits']} commits in the window): check those test-input "
                       "changes before blaming the environment.")
        else:
            out.append("Neither Albany nor Trilinos changed between the last passing and first failing run"
                       + (" and ali-perf-tests had no commits in the window" if pt.get("status") == "unchanged" else "")
                       + ": a code change cannot explain it (look at environment, machine, inputs).")
    be = ev.get("build_errors") or {}
    if be and not be["errors"]:
        out.append(f"Build {be['build_id']} has {be['count']} build errors, but none is in the local cache "
                   f"(older snapshots stored warnings first); use build_triage({be['build_id']}) to fetch them.")
    elif be:
        out.append(f"Build {be['build_id']} has {be['count']} build errors, e.g. "
                   + " | ".join(f"{e['file']}:{e['line']}: {e['message'][-160:]}" for e in be["errors"][:2]))
        for name in ("albany", "trilinos"):
            for u in ev["code"][name].get("units", []):
                m = u["signals"].get("matches_build_errors") or {}
                if m.get("files") or m.get("identifiers"):
                    out.append(f"{name} PR #{u['pr']} changes "
                               + (f"files named in the compile errors ({', '.join(m['files'])})" if m.get("files") else "")
                               + (" and " if m.get("files") and m.get("identifiers") else "")
                               + (f"code mentioning {', '.join(m['identifiers'])}" if m.get("identifiers") else ""))
    st = ev.get("stability") or {}
    per_test = ev.get("stability_tests") or []
    flaky = [s for s in per_test if s.get("intermittent")]
    if st.get("inference") and not (flaky and st.get("intermittent")):
        out.append(f"Stability: {st['inference']}.")
    if flaky:
        out.append(f"Stability: {len(flaky)} of {len(per_test)} failing tests passed again on a later day (with the "
                   "code that failed, or before failing again): the failure is intermittent, so a code change in "
                   "this range is unlikely to be the cause ("
                   + "; ".join(f"{s['test']}: {', '.join(s['statuses'])}" for s in flaky[:4]) + ").")
    elif any(s.get("passed_again") for s in per_test) and not st.get("inference"):
        out.append("Stability: some failing tests passed again later with newer code ("
                   + "; ".join(f"{s['test']}: {', '.join(s['statuses'])}" for s in per_test if s.get("passed_again"))
                   + "): either intermittent or fixed by a later change.")
    for name in ("albany", "trilinos"):
        r = ev["code"][name]
        if r.get("status") == "unchanged":
            out.append(f"{name}: unchanged.")
            continue
        if r.get("status") != "changed":
            out.append(f"{name}: {r.get('status')}")
            continue
        n_pr = sum(1 for u in r["units"] if u["pr"])
        out.append(f"{name}: {r['n_commits']} commits ({r['n_first_parent']} on the first-parent line), "
                   f"{n_pr} PRs." + (f" WARNING: {r['warning']}" if r.get("warning") else ""))
        if r.get("test_value_changes"):
            out.append(f"{name}: the range edits regression reference values ('Test Value') in "
                       f"{len(r['test_value_changes'])} test files, which signals an intended numerical change.")
        if name == "trilinos":
            for u in r["units"]:
                s = u["signals"]
                if s.get("source_files", 0) == 0:
                    out.append(f"trilinos PR #{u['pr']}: only tests/CI/docs changed, cannot change Albany results.")
                elif not s.get("packages"):
                    out.append(f"trilinos PR #{u['pr']}: changes no package sources (only top-level files).")
                elif "enabled" in s and not s["enabled"]:
                    out.append(f"trilinos PR #{u['pr']}: touches {', '.join(s['packages'])}, not enabled in "
                               f"Albany's Trilinos build on this site.")
    pt = ev.get("perf_tests") or {}
    if pt.get("status") == "changed":
        t = pt.get("touches_failing_definitions")
        out.append(f"ali-perf-tests: {pt['n_commits']} commits in the window"
                   + (f"; they modify the failing tests' input files {t}" if t else
                      "; none of them modifies the failing tests' input files"))
    elif pt.get("status"):
        out.append(f"ali-perf-tests: {pt['status']}")
    from repos import same_commit

    seen_paths = set()
    for d in ev.get("definitions", []):
        if not d.get("shared_runs") or d.get("path") in seen_paths:
            continue
        seen_paths.add(d["path"])
        parts = []
        for r in d["shared_runs"]:
            other = "the same Albany" if same_commit(r["albany"], d.get("albany")) else \
                f"a different Albany ({r['albany'] or 'unknown'}; the failing run used {d.get('albany')})"
            parts.append(f"{r['test']} @ {r['site']} ({r['status']} on {r['day']}, {other})")
        out.append(f"Updating the reference values in {d['repo']}:{d['path']} would also change the expected values "
                   f"of: {'; '.join(parts)}. A test on a different Albany would then compare against values for code it "
                   f"does not run, so it may start failing until that machine updates.")
    for d in ev.get("definitions", [])[:3]:
        if d.get("checks"):
            out.append(f"{d['test']}: defined in {d['repo']}:{d['path']} ({d['rev']}); " + "; ".join(d["checks"])
                       + (f"; the same file is also used by {', '.join(d['shared_with'])}" if d.get("shared_with")
                          else ""))
    return out


def render(ev: dict, max_units: int = 6) -> str:
    lines = [f"Investigation of incident {ev['incident']}: {ev['title']}", "", "Findings (deterministic):"]
    lines += [f"- {s}" for s in ev["summary"]]
    for name in ("albany", "trilinos"):
        r = ev["code"][name]
        if r.get("status") != "changed":
            continue
        lines.append(f"\n{name} {r['from'][:11]}..{r['to'][:11]} ({r['slug']}), PR units ranked by signals:")
        for u in r["units"][:max_units]:
            s = u["signals"]
            sig = []
            if s.get("changes_test_values"):
                sig.append(f"edits Test Values in {len(s['changes_test_values'])} files")
            if s.get("touches_failing_definitions"):
                sig.append("edits the failing test's own input file")
            m = s.get("matches_build_errors") or {}
            if m.get("files") or m.get("identifiers"):
                sig.append("matches compile errors: " + ", ".join(m.get("files", []) + m.get("identifiers", [])))
            if "area_files" in s:
                sig.append(f"{s['area_files']} files in the tests' code area")
            if "packages" in s:
                sig.append("packages " + (", ".join(s["packages"]) or "-")
                           + (f" (enabled: {', '.join(s['enabled']) or 'none'})" if "enabled" in s else ""))
            sig.append(f"{s['source_files']}/{s['n_files']} source files")
            if s.get("keywords"):
                sig.append("keywords: " + ", ".join(s["keywords"]))
            pr = f"PR #{u['pr']}" if u["pr"] else "no PR"
            lines.append(f"- [{u['score']}] {pr}: {u.get('title', '')}" + (f"  {u['url']}" if u.get("url") else ""))
            lines.append(f"    {'; '.join(sig)}; commits: " + ", ".join(c["sha"] for c in u["commits"][:6]))
            if u.get("labels"):
                lines.append(f"    labels: {', '.join(u['labels'])}")
            if u.get("body"):
                lines.append("    description: " + u["body"].replace("\n", " ")[:500])
            lines.append("    files: " + ", ".join(p for _, p in u["files"][:10])
                         + (f" ... (+{u['n_files'] - 10})" if u["n_files"] > 10 else ""))
            dx = u.get("diff_excerpt")
            if dx and dx.get("text"):
                lines.append(f"    code diff excerpt of the top suspect ({len(dx['files'])} of {dx['of_source_files']} "
                             f"source files, {dx['range']}; use show_diff for more):")
                lines += ["      " + ln for ln in dx["text"].splitlines()]
        if len(r["units"]) > max_units:
            lines.append(f"- ... {len(r['units']) - max_units} more units with lower scores: "
                         + "; ".join(f"#{u['pr']} {u.get('title', '')[:50]}" for u in r["units"][max_units:max_units + 8]))
        if r.get("test_value_changes"):
            lines.append("  files whose Test Values change: " + ", ".join(sorted(r["test_value_changes"]))[:800])
    if ev.get("config"):
        lines.append("\nDoes the changed code apply to these tests? Parameters the top Albany suspect's changed lines "
                     "depend on, and their values in the failing tests' inputs:")
        for r in ev["config"]:
            via = f" (via {r['via']} = input key '{r['key']}', default {r.get('default')})" if r.get("via") else ""
            vals = r["values"] if isinstance(r["values"], str) else "; ".join(f"{k}: {v}" for k, v in r["values"].items())
            lines.append(f"- {r['param']}: {r['how']}{via} -> {vals}")
    pt = ev.get("perf_tests") or {}
    if pt.get("status") == "changed":
        lines.append(f"\nali-perf-tests {pt['from'][:11]}..{pt['to'][:11]} ({pt['note']}):")
        for c in pt["commits"][:8]:
            lines.append(f"- {c['sha']} {c['date']} {c['subject']}")
        if pt.get("definition_diff"):
            lines.append("  diff of the failing tests' input files:\n" + pt["definition_diff"][:1500])
    lines.append("\nScores are heuristic signal counts, not probabilities. Read the PR descriptions before "
                 "concluding; recommend a human check and, if needed, a git bisect.")
    return "\n".join(lines)


# ---- optional LLM judgement (stateless sub-calls, one per suspect PR) ------------------------

JUDGE_SYSTEM = (
    "You assess whether one code change (a pull request) explains a test failure in the Albany land-ice code "
    "and its Trilinos dependencies. You get the failure facts and the PR (title, description, files, diff "
    "excerpt). Be skeptical: a PR that only touches CI, docs or unrelated packages is 'none'. A PR that "
    "deliberately changes equations/discretisation and also updates other tests' reference values signals an "
    "intended numerical change. Base every claim on the given text.")


def _judge_schema():
    import pydantic

    class PRJudgement(pydantic.BaseModel):
        relevance: str = pydantic.Field(description="high | medium | low | none")
        intended_numerical_change: bool = pydantic.Field(
            description="the PR deliberately changes computed results (e.g. bug fix in equations)")
        mechanism: str = pydantic.Field(description="one or two sentences: how this PR could change the result")
        evidence: list[str] = pydantic.Field(description="short quotes or file names from the input")

    return PRJudgement


def judge(ev: dict, repos: Repos, router, max_per_repo: int = 3) -> list[dict]:
    """Ask the cheap `subcall` model about the top PR units. Returns [{repo, pr, title, judgement}]."""
    schema = _judge_schema()
    failure = "\n".join(ev["summary"][:6])
    t0 = ev.get("definitions", [{}])[0] if ev.get("definitions") else {}
    out = []
    for name in ("albany", "trilinos"):
        r = ev["code"][name]
        if r.get("status") != "changed":
            continue
        repo = repos[name]
        for u in r["units"][:max_per_repo]:
            if u["signals"].get("source_files", 0) == 0:
                out.append({"repo": name, "pr": u["pr"], "title": u.get("title"),
                            "judgement": {"relevance": "none", "intended_numerical_change": False,
                                          "mechanism": "only tests/CI/docs changed", "evidence": []}})
                continue
            paths = [p for _, p in u["files"] if not NON_SOURCE.search(p)][:6]
            diff = ""
            try:
                c_new, c_old = u["commits"][0]["sha"], u["commits"][-1]["sha"]
                base = repo.commit(repo.rev(c_old)).parents[0]
                diff = repo.diff(base, repo.rev(c_new), paths, context=2)[:5000]
            except (GitError, IndexError, TypeError):
                pass
            user = (f"FAILURE ({ev['kind']} in {ev['build']} @ {ev['site']}, {ev['n_tests']} tests):\n{failure}\n"
                    f"Example test definition: {t0.get('path')} {t0.get('checks')}\n\n"
                    f"PR #{u['pr']} in {name}: {u.get('title')}\nlabels: {u.get('labels')}\n"
                    f"description: {u.get('body', '')[:1500]}\nfiles: {[p for _, p in u['files']]}\n"
                    f"signals: {u['signals']}\n\ndiff excerpt:\n{diff}")
            try:
                j = router.call_json("subcall", JUDGE_SYSTEM, user, schema).model_dump()
            except Exception as exc:  # a failed judgement must not lose the deterministic evidence
                j = {"error": f"{type(exc).__name__}: {str(exc)[:200]}"}
            out.append({"repo": name, "pr": u["pr"], "title": u.get("title"), "judgement": j})
    return out
