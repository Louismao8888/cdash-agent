"""Local git clones of the code/test/data repositories, plus a small cached GitHub API client.

Commit ranges, changed files and diffs come from local partial clones (no API rate limit):
    data/repos/albany.git          sandialabs/Albany, master      blobless   (~20 MB)
    data/repos/trilinos.git        trilinos/Trilinos, develop     blobless   (~120 MB)
    data/repos/ali-perf-tests.git  sandialabs/ali-perf-tests      full       (~50 MB)
    data/repos/ali-perf-data.git   sandialabs/ali-perf-data       blobless, depth 1 (files fetched on demand)
File contents are fetched lazily by git when a diff or `show` needs them.

Commit -> PR, most reliable first: the merge/squash message ("Merge pull request #N", "... (#N)"),
then GET /repos/{o}/{r}/commits/{sha}/pulls (needs GITHUB_TOKEN for a useful rate limit; cached),
then, offline, matching (author email, author date, subject) against commits of refs/pull/*/head,
which finds rebase-merged PRs such as Albany #1222.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import requests

from snapshot import DATA_DIR

REPOS_DIR = DATA_DIR / "repos"
FETCH_EVERY_S = 30 * 60


@dataclass(frozen=True)
class RepoSpec:
    name: str
    slug: str            # owner/repo on GitHub
    branch: str
    filter: str | None   # git partial-clone filter
    depth: int | None = None
    pr_refs: bool = False  # also mirror refs/pull/*/head (small repos only)


REPO_SPECS = {
    "albany": RepoSpec("albany", "sandialabs/Albany", "master", "blob:none", pr_refs=True),
    "trilinos": RepoSpec("trilinos", "trilinos/Trilinos", "develop", "blob:none"),
    "ali-perf-tests": RepoSpec("ali-perf-tests", "sandialabs/ali-perf-tests", "master", None, pr_refs=True),
    "ali-perf-data": RepoSpec("ali-perf-data", "sandialabs/ali-perf-data", "master", "blob:none", depth=1),
}

MERGE_RE = re.compile(r"^Merge pull request #(\d+) from (\S+)")
SQUASH_RE = re.compile(r"\(#(\d+)\)\s*$")


class GitError(RuntimeError):
    pass


@dataclass
class Commit:
    sha: str
    parents: list[str]
    author: str
    email: str
    author_date: str
    commit_date: str
    subject: str
    body: str = ""
    prs: list[int] = field(default_factory=list)
    pr_source: str | None = None

    @property
    def short(self) -> str:
        return self.sha[:11]

    @property
    def is_merge(self) -> bool:
        return len(self.parents) > 1

    def to_dict(self) -> dict:
        return asdict(self)


def same_commit(a: str | None, b: str | None) -> bool | None:
    """Short SHAs of different lengths name the same commit if one is a prefix of the other."""
    if not a or not b:
        return None
    return a.startswith(b) or b.startswith(a)


class LocalRepo:
    def __init__(self, spec: RepoSpec, root: Path = REPOS_DIR, offline: bool = False, log=lambda *_: None):
        self.spec, self.offline, self._log = spec, offline, log
        self.path = root / f"{spec.name}.git"
        self._rev_cache: dict[str, str | None] = {}

    # ---- plumbing ---------------------------------------------------------------------

    def git(self, *args: str, timeout: float = 600, check: bool = True) -> str:
        env = {**os.environ, "GIT_TERMINAL_PROMPT": "0"}
        try:
            p = subprocess.run(["git", "--git-dir", str(self.path), *args], capture_output=True, text=True,
                               timeout=timeout, env=env, errors="replace")
        except subprocess.TimeoutExpired as exc:
            raise GitError(f"git {' '.join(args[:3])} timed out after {timeout}s") from exc
        if check and p.returncode != 0:
            raise GitError(f"git {' '.join(args[:4])} failed: {p.stderr.strip()[:500]}")
        return p.stdout

    @property
    def url(self) -> str:
        return f"https://github.com/{self.spec.slug}.git"

    def exists(self) -> bool:
        return (self.path / "HEAD").exists()

    def ensure(self) -> "LocalRepo":
        if self.exists():
            return self
        if self.offline:
            raise GitError(f"repository {self.spec.name} is not cloned yet (offline mode)")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        args = ["git", "clone", "--bare", "--single-branch", "--branch", self.spec.branch]
        if self.spec.filter:
            args.append(f"--filter={self.spec.filter}")
        if self.spec.depth:
            args += ["--depth", str(self.spec.depth)]
        self._log(f"[repos] cloning {self.spec.slug} ({self.spec.branch}) into {self.path} ...")
        p = subprocess.run(args + [self.url, str(self.path)], capture_output=True, text=True, timeout=1800,
                           env={**os.environ, "GIT_TERMINAL_PROMPT": "0"})
        if p.returncode != 0:
            raise GitError(f"clone of {self.spec.slug} failed: {p.stderr.strip()[:500]}")
        self._fetch()
        return self

    @property
    def refspecs(self) -> list[str]:
        """What a fetch updates. `git clone --bare` writes no fetch refspec, so without these the branch ref
        never moves (objects would only land in FETCH_HEAD)."""
        specs = [f"+refs/heads/{self.spec.branch}:refs/heads/{self.spec.branch}"]
        if self.spec.pr_refs:
            specs.append("+refs/pull/*/head:refs/pull/*/head")
        return specs

    def _has_refspecs(self) -> bool:
        have = self.git("config", "--get-all", "remote.origin.fetch", check=False).split()
        return all(spec in have for spec in self.refspecs)

    def _ensure_refspecs(self) -> None:
        """Write the refspecs into the config too (migrates clones made before they were set), so a manual
        `git fetch` in the clone behaves the same."""
        have = self.git("config", "--get-all", "remote.origin.fetch", check=False).split()
        for spec in self.refspecs:
            if spec not in have:
                self.git("config", "--add", "remote.origin.fetch", spec)

    def _fetch(self) -> None:
        self._ensure_refspecs()
        # Explicit refspecs on the command line: the branch ref is updated even if the config is incomplete.
        args = ["fetch", "--quiet", "--prune", "origin"]
        if self.spec.depth:
            args += ["--depth", str(self.spec.depth)]
        self.git(*args, *self.refspecs, timeout=1800)
        (self.path / "agent_last_fetch").write_text(str(time.time()))

    def fetch(self, max_age_s: float = FETCH_EVERY_S) -> bool:
        """Fetch if the last fetch is older than max_age_s. Returns True if it fetched."""
        if self.offline:
            return False
        self.ensure()
        stamp = self.path / "agent_last_fetch"
        if (stamp.exists() and time.time() - float(stamp.read_text() or 0) < max_age_s
                and self._has_refspecs()):  # a clone made before the refspec fix is fetched right away
            return False
        self._log(f"[repos] fetching {self.spec.slug} ...")
        self._fetch()
        self._rev_cache.clear()
        return True

    @property
    def branch_ref(self) -> str:
        return f"refs/heads/{self.spec.branch}"

    # ---- queries ------------------------------------------------------------------------

    def rev(self, ref: str | None) -> str | None:
        """Full SHA for a (short) commit id, fetching once if it is unknown locally."""
        if not ref:
            return None
        if ref in self._rev_cache:
            return self._rev_cache[ref]
        self.ensure()
        out = self.git("rev-parse", "--verify", "--quiet", f"{ref}^{{commit}}", check=False).strip()
        if not out and self.fetch(max_age_s=0):
            out = self.git("rev-parse", "--verify", "--quiet", f"{ref}^{{commit}}", check=False).strip()
        self._rev_cache[ref] = out or None
        return out or None

    def is_ancestor(self, a: str, b: str) -> bool:
        p = subprocess.run(["git", "--git-dir", str(self.path), "merge-base", "--is-ancestor", a, b],
                           capture_output=True)
        return p.returncode == 0

    _FMT = "%H%x1f%P%x1f%an%x1f%ae%x1f%aI%x1f%cI%x1f%s%x1f%b%x1e"

    def _parse_log(self, out: str) -> list[Commit]:
        commits = []
        for rec in out.split("\x1e"):
            rec = rec.strip("\n")
            if not rec:
                continue
            f = rec.split("\x1f")
            commits.append(Commit(f[0], f[1].split(), f[2], f[3], f[4], f[5], f[6], f[7].strip()))
        return commits

    def log(self, base: str, head: str, first_parent: bool = False, paths: list[str] | None = None,
            limit: int | None = None) -> list[Commit]:
        """Commits reachable from head but not from base (base..head), newest first."""
        args = ["log", f"--format={self._FMT}"]
        if first_parent:
            args.append("--first-parent")
        if limit:
            args.append(f"-n{limit}")
        args.append(f"{base}..{head}")
        if paths:
            args += ["--", *paths]
        return self._parse_log(self.git(*args))

    def count(self, base: str, head: str, first_parent: bool = False) -> int:
        args = ["rev-list", "--count"] + (["--first-parent"] if first_parent else []) + [f"{base}..{head}"]
        return int(self.git(*args).strip() or 0)

    def commit(self, sha: str) -> Commit:
        return self._parse_log(self.git("log", "-1", f"--format={self._FMT}", sha))[0]

    def changed_files(self, base: str, head: str) -> list[tuple[str, str]]:
        """(status, path) for the net change base..head (trees only; no blobs needed)."""
        out = self.git("diff", "--name-status", "--no-renames", base, head)
        return [tuple(line.split("\t", 1)) for line in out.splitlines() if "\t" in line]

    def commit_files(self, c: Commit) -> list[tuple[str, str]]:
        """Files a commit changed; for a merge commit, relative to its first parent (= what the PR brought)."""
        if not c.parents:
            return []
        return self.changed_files(c.parents[0], c.sha)

    def diff(self, base: str, head: str, paths: list[str] | None = None, context: int = 3,
             ignore_space: bool = False) -> str:
        args = ["diff", f"-U{context}", "--no-renames"] + (["-w"] if ignore_space else []) + [base, head]
        if paths:
            args += ["--", *paths]
        return self.git(*args, timeout=900)

    def show(self, rev: str, path: str) -> str | None:
        out = subprocess.run(["git", "--git-dir", str(self.path), "show", f"{rev}:{path}"], capture_output=True,
                             timeout=600)
        return out.stdout.decode("utf-8", "replace") if out.returncode == 0 else None

    def show_bytes(self, rev: str, path: str) -> bytes | None:
        out = subprocess.run(["git", "--git-dir", str(self.path), "show", f"{rev}:{path}"], capture_output=True,
                             timeout=600)
        return out.stdout if out.returncode == 0 else None

    def ls(self, rev: str, prefix: str = "") -> list[str]:
        args = ["ls-tree", "-r", "--name-only", rev]
        if prefix:
            args += ["--", prefix]
        return self.git(*args).splitlines()

    def rev_before(self, when_iso: str) -> str | None:
        """Last commit on the tracked branch committed at or before a time (what a `git pull` then got)."""
        self.ensure()
        self.fetch()  # the branch ref must be current, or a recent time resolves to an old commit (throttled)
        out = self.git("rev-list", "-1", "--first-parent", f"--before={when_iso}", self.branch_ref, check=False)
        return out.strip() or None

    # ---- commit -> PR --------------------------------------------------------------------

    def pr_head_index(self) -> dict[tuple, list[int]]:
        """(author email, author date, subject) -> PR numbers, from refs/pull/*/head (rebase merges)."""
        if not self.spec.pr_refs:
            return {}
        idx_path = self.path / "agent_pr_index.json"
        refs = self.git("for-each-ref", "--format=%(refname) %(objectname)", "refs/pull").split("\n")
        sig = hashlib.sha1("\n".join(refs).encode()).hexdigest()
        if idx_path.exists():
            cached = json.loads(idx_path.read_text())
            if cached.get("sig") == sig:
                return {tuple(k.split("\x1f")): v for k, v in cached["index"].items()}
        index: dict[tuple, list[int]] = {}
        for line in refs:
            m = re.match(r"refs/pull/(\d+)/head (\w+)", line)
            if not m:
                continue
            n, head = int(m.group(1)), m.group(2)
            base = self.git("merge-base", head, self.branch_ref, check=False).strip()
            rng = f"{base}..{head}" if base else head
            out = self.git("log", "--format=%ae%x1f%aI%x1f%s", "-n200", rng, check=False)
            for rec in out.splitlines():
                key = tuple(rec.split("\x1f"))
                if len(key) == 3 and n not in index.setdefault(key, []):
                    index[key].append(n)
        idx_path.write_text(json.dumps({"sig": sig, "index": {"\x1f".join(k): v for k, v in index.items()}}))
        return index


class GitHubAPI:
    """Read-only GitHub REST client with ETag caching in the Store and a rate-limit guard."""

    def __init__(self, store=None, token: str | None = None, offline: bool = False, min_remaining: int = 50):
        self.store, self.offline, self.min_remaining = store, offline, min_remaining
        self.token = token if token is not None else os.environ.get("GITHUB_TOKEN")
        self.session = requests.Session()
        self.session.headers.update({"Accept": "application/vnd.github+json", "X-GitHub-Api-Version": "2022-11-28",
                                     "User-Agent": "cdash-perf-agent/0.2"})
        if self.token:
            self.session.headers["Authorization"] = f"Bearer {self.token}"
        self.remaining: int | None = None
        self.calls = 0

    def get(self, path: str, params: dict | None = None, max_age_s: float = 7 * 86400):
        url = "https://api.github.com" + path
        if params:
            url += "?" + "&".join(f"{k}={v}" for k, v in sorted(params.items()))
        etag, body, fetched = self.store.http_get(url) if self.store else (None, None, None)
        if body is not None and (self.offline or (fetched and time.time() - fetched < max_age_s)):
            return json.loads(body)
        if self.offline:
            raise GitError(f"GitHub API not available offline and {path} is not cached")
        if self.remaining is not None and self.remaining < self.min_remaining:
            if body is not None:
                return json.loads(body)
            raise GitError(f"GitHub API rate limit nearly exhausted ({self.remaining} left); set GITHUB_TOKEN")
        headers = {"If-None-Match": etag} if etag and body is not None else {}
        resp = self.session.get(url, headers=headers, timeout=60)
        self.calls += 1
        rem = resp.headers.get("X-RateLimit-Remaining")
        self.remaining = int(rem) if rem and rem.isdigit() else self.remaining
        if resp.status_code == 304 and body is not None:
            if self.store:
                self.store.http_put(url, etag, body)
            return json.loads(body)
        if resp.status_code == 404:
            return None
        if resp.status_code >= 400:
            raise GitError(f"GitHub API {resp.status_code} for {path}: {resp.text[:300]}")
        if self.store:
            self.store.http_put(url, resp.headers.get("ETag"), resp.text)
        return resp.json()

    def commit_pulls(self, slug: str, sha: str) -> list[int]:
        data = self.get(f"/repos/{slug}/commits/{sha}/pulls", max_age_s=30 * 86400) or []
        return [p["number"] for p in data if p.get("merged_at")] or [p["number"] for p in data]

    def pull(self, slug: str, number: int) -> dict | None:
        p = self.get(f"/repos/{slug}/pulls/{number}", max_age_s=86400)
        if not p:
            return None
        files = []
        for page in (1, 2, 3):
            chunk = self.get(f"/repos/{slug}/pulls/{number}/files", {"per_page": 100, "page": page},
                             max_age_s=86400) or []
            files += [{"path": f["filename"], "status": f["status"], "additions": f["additions"],
                       "deletions": f["deletions"]} for f in chunk]
            if len(chunk) < 100:
                break
        return {"number": p["number"], "title": p["title"], "state": p["state"], "merged_at": p.get("merged_at"),
                "author": (p.get("user") or {}).get("login"), "base": p["base"]["ref"], "head": p["head"]["ref"],
                "labels": [lb["name"] for lb in p.get("labels", [])], "body": p.get("body") or "",
                "url": p["html_url"], "commits": p.get("commits"), "changed_files": p.get("changed_files"),
                "additions": p.get("additions"), "deletions": p.get("deletions"), "files": files}


class Repos:
    """The repositories the agent investigates, with PR attribution."""

    def __init__(self, store=None, offline: bool = False, root: Path = REPOS_DIR, log=lambda *_: None,
                 api: GitHubAPI | None = None):
        self.offline, self.log = offline, log
        self.repos = {name: LocalRepo(spec, root, offline, log) for name, spec in REPO_SPECS.items()}
        self.api = api or GitHubAPI(store, offline=offline)

    def __getitem__(self, name: str) -> LocalRepo:
        return self.repos[name]

    def attribute_prs(self, name: str, commits: list[Commit], use_api: bool = True) -> None:
        """Fill Commit.prs / pr_source in place."""
        repo = self.repos[name]
        index = None
        for c in commits:
            m = MERGE_RE.match(c.subject) or SQUASH_RE.search(c.subject)
            if m:
                c.prs, c.pr_source = [int(m.group(1))], "commit message"
                continue
            if use_api and not self.offline and self.api.token:
                try:
                    prs = self.api.commit_pulls(repo.spec.slug, c.sha)
                except GitError:
                    prs = []
                if prs:
                    c.prs, c.pr_source = prs, "GitHub API"
                    continue
            if index is None:
                index = repo.pr_head_index()
            prs = index.get((c.email, c.author_date, c.subject), [])
            if prs:
                c.prs, c.pr_source = prs, "PR head match"

    def pull(self, name: str, number: int) -> dict | None:
        return self.api.pull(self.repos[name].spec.slug, number)
