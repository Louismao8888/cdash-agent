"""Triage tools: new PASSED->FAILED failures, incidents, and the code changes behind them.

They use the multi-day DayStore (state["ds"]), the persistent Store (state["store"]), the local
repositories (state["repos"]) and ali-perf-data logs (state["perf"]). The deterministic work happens here;
the model reads compact results and does the reasoning.
"""

from __future__ import annotations

import re
from datetime import date

import investigate as inv
import regress
import testdefs
from daydata import clip
from repos import REPO_SPECS, GitError
from tools import Tool, tool

REPO_NAMES = ", ".join(n for n in REPO_SPECS if n != "ali-perf-data")


def _day_of_incident(incident_id: str) -> date | None:
    m = re.match(r"I(\d{2})(\d{2})(\d{2})-", incident_id)
    return date(2000 + int(m.group(1)), int(m.group(2)), int(m.group(3))) if m else None


def make_triage_tools(state: dict) -> list[Tool]:
    ds, store = state["ds"], state["store"]

    def scan(d: date, lookback: int):
        s = regress.detect(ds, d, lookback=lookback, perf=state.get("perf"))
        incidents = regress.group(s)
        for i in incidents:
            store.upsert_incident(i)
        return s, incidents

    def incident(incident_id: str) -> dict | None:
        inc = store.incident(incident_id)
        if inc is None and (d := _day_of_incident(incident_id)):
            scan(d, state.get("lookback", 7))
            inc = store.incident(incident_id)
        return inc

    @tool(level="fetch")
    def new_failures(day: str | None = None, lookback_days: int = 7, site: str | None = None,
                     kind: str | None = None, limit: int = 15) -> str:
        """Tests that newly changed from PASSED to FAILED on a CDash day, grouped into incidents (same site,
        build, failure kind and Albany/Trilinos commit pair). Each test is compared with its most recent real
        result in the previous days (NOT_RUN and missing days are skipped). Start here for "what broke",
        "new failures", "which commit caused this". Kinds: numerical (regression comparison outside tolerance),
        build_broken, timeout, crash, gpu_fault, kokkos_error, exception, missing_input, launch_env, ...

        Args:
            day: "YYYY-MM-DD" (default: the current day of the session).
            lookback_days: How many earlier days to search for the last result (default 7).
            site: Optional substring of the site name, e.g. "blake".
            kind: Optional failure kind filter, e.g. "numerical".
            limit: Max incidents to list (default 15).
        """
        d = date.fromisoformat(day) if day else state["date"]
        s, incidents = scan(d, lookback_days)
        if site:
            incidents = [i for i in incidents if site.lower() in i["site"].lower()]
        if kind:
            incidents = [i for i in incidents if i["kind"] == kind]
        return clip(regress.render_scan(s, incidents, limit))

    @tool
    def list_incidents(status: str = "open", limit: int = 20) -> str:
        """Incidents stored by earlier scans (any day), with status and the conclusion recorded so far.

        Args:
            status: "open", "explained", "needs-human", "dismissed" or "all" (default "open").
            limit: Max rows (default 20).
        """
        rows = store.incidents(status, limit)
        if not rows:
            return f"No incidents with status {status}. Run new_failures for a day first."
        lines = ["id | day | status | tests | kind | site | build | conclusion"]
        for r in rows:
            lines.append(f"{r['id']} | {r['first_day']} | {r['status']} | {r['n_tests']} | {r['kind']} | {r['site']} | "
                         f"{r['build']} | {(r['conclusion'] or '-')[:120]}")
        return "\n".join(lines)

    @tool
    def get_incident(incident_id: str, max_tests: int = 10) -> str:
        """Details of one incident: for every test, the last passing and first failing run (test/build ids,
        Albany and Trilinos commits), computed vs expected values with tolerance excess, the last passing
        value, evidence for non-numerical failures, and how the failure behaved on later days.

        Args:
            incident_id: Incident id from new_failures, e.g. "I261007-151b58".
            max_tests: Max tests to show in full (default 10).
        """
        inc = incident(incident_id)
        if inc is None:
            return f"No incident {incident_id}. Use new_failures(day) to find incidents."
        return clip(regress.render_incident(inc, max_tests))

    @tool
    def get_transition(transition_id: str) -> str:
        """One test's PASSED->FAILED transition in full (id "<day>:<first failing test id>").

        Args:
            transition_id: e.g. "2026-10-07:520334455".
        """
        t = store.transition(transition_id)
        if t is None:
            return f"No transition {transition_id}; run new_failures for that day first."
        return regress.render_transition(t) + f"\n  incident: {t.get('incident_id')}"

    @tool(level="fetch")
    def investigate(incident_id: str, refresh: bool = False, judge: bool = False) -> str:
        """Explain an incident from the code side: commits and PRs between the last passing and the first failing
        run in Albany, Trilinos and (perf tests) ali-perf-tests; changed files; per-PR signals (edits regression
        Test Values, touches the tests' code area, Trilinos package enabled in Albany, CI-only); the failing
        tests' own yaml and whether its Test Value matches the expected value; stability on later days.
        Results are cached per commit range.

        Args:
            incident_id: Incident id, e.g. "I261007-151b58".
            refresh: Recompute instead of using the cached result (default false).
            judge: Also ask the cheap sub-call model to rate the top PRs (one stateless call each; default false).
        """
        inc = incident(incident_id)
        if inc is None:
            return f"No incident {incident_id}. Use new_failures(day) first."
        ev = inv.investigate(inc, ds, state["repos"], store, refresh=refresh)
        for name in ("albany", "trilinos"):
            c = ev["code"][name]
            if c.get("from_full") and c.get("to_full"):
                state.setdefault("ranges", {})[name] = (c["from_full"], c["to_full"])
                state["code_ranges_found"] = True   # code mode then requires reading a diff (agent.py)
        pt = ev.get("perf_tests") or {}
        if pt.get("from") and pt.get("to") and pt["from"] != pt["to"]:
            state.setdefault("ranges", {})["ali-perf-tests"] = (pt["from"], pt["to"])
            state["code_ranges_found"] = True
        text = inv.render(ev)
        if judge and state.get("router") is not None:
            js = inv.judge(ev, state["repos"], state["router"])
            state.setdefault("judgements", []).extend(js)   # shown to the user under the answer (agent.py)
            text += "\n\nSub-call judgements (cheap model, verify against the evidence above):\n" + "\n".join(
                f"- {j['repo']} PR #{j['pr']} {j['title']}: {j['judgement']}" for j in js)
        return clip(text, 17000)  # evidence incl. a ~4.5k diff excerpt; ~4k tokens

    @tool(level="fetch")
    def commit_range(repo: str, base: str, head: str, first_parent: bool = True, path: str | None = None,
                     limit: int = 40) -> str:
        """Commits in base..head of a repository (from the local clone), with PR numbers and file counts.

        Args:
            repo: One of: albany, trilinos, ali-perf-tests.
            base: Older commit id (e.g. the last passing run's commit).
            head: Newer commit id.
            first_parent: Only the first-parent line, i.e. one row per merged PR (default true).
            path: Optional path prefix to restrict to, e.g. "src/landIce" or "packages/muelu".
            limit: Max commits (default 40).
        """
        if repo not in REPO_SPECS or repo == "ali-perf-data":
            return f"Unknown repo {repo!r}; choose from {REPO_NAMES}."
        r = state["repos"][repo]
        try:
            b, h = r.rev(base), r.rev(head)
            if not b or not h:
                return f"Commit not found in {r.spec.slug}: {base if not b else head}"
            commits = r.log(b, h, first_parent=first_parent, paths=[path] if path else None)
            total = len(commits)
            commits = commits[:limit]
            state["repos"].attribute_prs(repo, commits)
            lines = [f"{total} commits in {r.spec.slug} {base}..{head}"
                     + (" (first-parent)" if first_parent else "") + (f" touching {path}" if path else "")]
            if not r.is_ancestor(b, h):
                lines.append(f"WARNING: {base} is not an ancestor of {head}.")
            for c in commits:
                pr = f"#{c.prs[0]}" if c.prs else "-"
                lines.append(f"{c.short} | {c.commit_date[:16]} | {c.author} | PR {pr} | {len(r.commit_files(c))} files"
                             f" | {c.subject[:100]}")
            return clip("\n".join(lines))
        except GitError as exc:
            return f"git error: {exc}"

    @tool(level="fetch")
    def pr_details(repo: str, number: int) -> str:
        """Title, labels, description, merge date and changed files of a GitHub pull request (cached).

        Args:
            repo: One of: albany, trilinos, ali-perf-tests.
            number: PR number, e.g. 1222.
        """
        if repo not in REPO_SPECS:
            return f"Unknown repo {repo!r}; choose from {REPO_NAMES}."
        try:
            pr = state["repos"].pull(repo, number)
        except GitError as exc:
            return f"GitHub error: {exc}"
        if not pr:
            return f"No PR #{number} in {REPO_SPECS[repo].slug}."
        files = "\n".join(f"  {f['status']:8} +{f['additions']}/-{f['deletions']} {f['path']}" for f in pr["files"][:60])
        return clip(f"PR #{pr['number']} {pr['title']} ({pr['state']}, merged {pr['merged_at']}, by {pr['author']}, "
                    f"{pr['base']} <- {pr['head']})\n{pr['url']}\nlabels: {', '.join(pr['labels']) or '-'}\n"
                    f"{pr['commits']} commits, {pr['changed_files']} files, +{pr['additions']}/-{pr['deletions']}\n\n"
                    f"Description:\n{pr['body'][:4000]}\n\nFiles:\n{files}")

    @tool(level="fetch")
    def show_diff(repo: str, commit: str, base: str | None = None, path: str | None = None,
                  single_commit: bool = False, max_chars: int = 6000) -> str:
        """Read the code change itself, optionally limited to a path. Without `base`, if the commit lies inside the
        range of the incident investigated last, the diff covers that whole range (all commits between the last
        passing and the first failing run), so changes made in earlier commits of a PR are not missed.

        Args:
            repo: One of: albany, trilinos, ali-perf-tests.
            commit: Commit id, usually the newer end of the range (for a merge commit: the whole PR).
            base: Optional older commit; the diff is base..commit.
            path: Optional path or path prefix, e.g. "src/landIce/evaluators/LandIce_EnthalpyResid_Def.hpp".
            single_commit: Only this one commit against its first parent (default false).
            max_chars: Max characters (default 6000, max 11000).
        """
        if repo not in REPO_SPECS or repo == "ali-perf-data":
            return f"Unknown repo {repo!r}; choose from {REPO_NAMES}."
        r = state["repos"][repo]
        try:
            h = r.rev(commit)
            if not h:
                return f"Commit {commit} not found in {r.spec.slug}."
            note = ""
            if base:
                b = r.rev(base)
            else:
                b = (r.commit(h).parents or [None])[0]
                rng = state.get("ranges", {}).get(repo)
                if (not single_commit and rng and rng[0] != h and r.is_ancestor(rng[0], h)
                        and r.is_ancestor(h, rng[1])):
                    b = rng[0]
                    note = (f"(base defaulted to the start of the investigated incident range, {b[:11]}: this is the "
                            "net change of all commits in the range up to this commit; single_commit=true for one "
                            "commit)\n")
                elif not single_commit:
                    note = "(no investigated range contains this commit: showing this single commit only)\n"
            if not b:
                return "Cannot diff a root commit."
            text = r.diff(b, h, [path] if path else None)
        except GitError as exc:
            return f"git error: {exc}"
        if not text:
            return "Empty diff (nothing changed for this path)."
        limit = min(max_chars, 11000)
        stat = "\n".join(f"{s} {p}" for s, p in r.changed_files(b, h) if not path or p.startswith(path))[:1500]
        body = text if len(text) <= limit else text[:limit] + f"\n... [{len(text) - limit} more chars; narrow with path]"
        return f"diff {b[:11]}..{h[:11]} in {r.spec.slug}\n{note}{stat}\n\n{body}"

    @tool(level="fetch")
    def test_definition(test_id: str, context: int = 6) -> str:
        """Where a test is defined and its regression reference values: the yaml file in ali-perf-tests (perf
        tests) or Albany (Albany tests) at the revision the run used, the 'Regression For Response' entries with
        line numbers and tolerances, and which other tests/sites use the same file.

        Args:
            test_id: CDash test id, e.g. "520334455".
            context: Lines of yaml shown around each Test Value (default 6).
        """
        d = ds.find_test_day(test_id, around=state["date"])
        if d is None:
            return f"Test {test_id} is not in the cached days."
        run = next((r for r in ds.runs(d).values() if r.test_id == str(test_id) or str(test_id) in r.attempts), None)
        if run is None:
            return f"Test {test_id} not found on {d}."
        try:
            td = testdefs.locate(run, state["repos"])
        except GitError as exc:
            return f"git error: {exc}"
        if td is None:
            return f"No definition file is known for build {run.key.build} (only Albany and AlbanyPerfTests)."
        shared = testdefs.shared_users(run, [ds.runs(d)])
        lines = [f"{run.key.label()} on {d}: {td.repo}:{td.path} at {td.rev[:11]} ({td.method})"]
        if td.note:
            lines.append(f"note: {td.note}")
        if shared:
            lines.append("the same file is used by: " + ", ".join(shared))
        text = state["repos"][td.repo].show(td.rev, td.path) or ""
        flines = text.splitlines()
        for e in td.entries:
            lines.append(f"\n{e.kind} {e.response if e.response is not None else ''}"
                         f"{' param ' + str(e.parameter) if e.parameter is not None else ''}: {e.key} = {e.value_text} "
                         f"(line {e.line}, rel tol {e.rel_tol}, abs tol {e.abs_tol})")
            lo, hi = max(0, e.line - 1 - context), min(len(flines), e.line + 2)
            lines += [f"{i + 1:5}: {flines[i]}" for i in range(lo, hi)]
        if not td.entries:
            lines.append("no regression block found")
        for c in run.comparisons:
            lines.append(f"CDash comparison on {d}: {c['line']}")
        return clip("\n".join(lines))

    @tool(level="memory")
    def record_conclusion(incident_id: str, status: str, conclusion: str) -> str:
        """Store your proposed conclusion about an incident so later sessions and the user see it. This only writes
        the agent's own notes; it changes nothing in any repository. Only the user can mark an incident explained or
        dismissed (REPL /resolve, /dismiss). Still give the full analysis in your answer.

        Args:
            incident_id: Incident id.
            status: "needs-human" (your proposed cause, waiting for a human decision) or "open".
            conclusion: One to three sentences with the proposed cause and its evidence (commit/PR ids).
        """
        if status not in ("needs-human", "open"):
            return ('status must be "needs-human" or "open". Only the user can mark an incident "explained" or '
                    '"dismissed" (REPL /resolve or /dismiss).')
        if incident(incident_id) is None:
            return f"No incident {incident_id}."
        store.set_incident_status(incident_id, status, conclusion, by="agent", version=inv.evidence_version())
        return f"Recorded {status} for {incident_id} (proposed conclusion; the user confirms with /resolve)."

    @tool(level="memory")
    def remember(note: str, ref: str | None = None) -> str:
        """Save a fact for future sessions (e.g. a user preference, a known flaky test, a confirmed cause).
        Only save what is useful later; never secrets.

        Args:
            note: The fact, one or two sentences.
            ref: Optional reference it is about, e.g. an incident id, test name or PR "albany#1222".
        """
        n = store.add_note(note, "agent", ref, author="agent")
        return f"Saved note #{n}."

    @tool
    def recall(query: str | None = None, limit: int = 10) -> str:
        """Search saved notes (from the user and from earlier sessions).

        Args:
            query: Optional words that must all appear in the note or its reference.
            limit: Max notes (default 10).
        """
        notes = store.notes(query, limit=limit)
        if not notes:
            return "No matching notes."
        return "\n".join(f"#{n['id']} {n['created_at'][:16]} {n['author']}{' [' + n['ref'] + ']' if n['ref'] else ''}: "
                         f"{n['text']}" for n in notes)

    return [new_failures, list_incidents, get_incident, get_transition, investigate, commit_range, pr_details,
            show_diff, test_definition, record_conclusion, remember, recall]
