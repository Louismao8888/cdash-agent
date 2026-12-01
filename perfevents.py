"""Performance-regression events: the hand-over format between the detector and the agent.

The detector (a deterministic change-point method over the ali-perf-data timer series, written by the other
team members) finds PASSED tests whose timers shifted. It writes one JSON object per line (JSONL), schema
"perf-event/1". The agent reads these events and does the rest itself (perfregress.py): machine, values before and
after, last good / first bad run, commit range, PRs. So an event only has to say *what* changed and *when*:

    {"schema": "perf-event/1",
     "event_id": "humboldt-1-10km_cop_fea_np96|Total Fill Time|2026-06-01",
     "case": "humboldt-1-10km_cop_fea_np96", "timer": "Total Fill Time",
     "date": "2026-06-01", "label": "shift", "direction": "slower",
     "window": {"start": "2026-05-27", "end": "2026-06-06"},    # uncertainty (CI) of the change point
     "site": null,                                                # optional; the agent finds it if missing
     "timer_group": "fill", "end_to_end": false,
     "suspect_packages": ["Albany", "Tpetra", "Phalanx", "Sacado", "Kokkos"],
     "solver": null, "problem": "cop",
     "stats": {"pct": 2.6, "p": 0.004, "snr": 3.1, "run": 6, "lasts_days": 11.0},
     "series": {"series_id": 3, "idx": 425, "data_hash": "..."},
     "detector": {"name": "label_master", "criteria": {...}},
     "review": {"labeler": "tianji", "reviewed": true}, "note": "..."}

Two producers:
- `python perfevents.py from-pelt EVENTS.jsonl OBSERVATIONS.csv OUT.jsonl`: the PELT detector of model/
  (`flag-performance-changes`). Every boundary becomes a label "candidate" event (a detection that needs evidence,
  not a confirmed regression) with the investigation window of the team's policy:
      window          previous_observation_date .. estimated_change_date: the last run of the old segment and the
                      first run of the new one ("source": "tested-runs"; their tested commits bound the range)
      expanded window three more observations on each side of that pair, never past the neighbouring
                      boundaries of the same series (used when the evidence of the tight window is inconclusive).
                      It is not a confidence interval: it covers a true boundary up to 3 runs from PELT's (the +-3
                      run tolerance the detector was selected with); with boundary index i the commit range runs
                      from observation i-4 to i+3.
  The detector's direction and change_percent (stats.pct) are kept unchanged.
- `python perfevents.py convert label_master.csv OUT.jsonl`: the labelled CSV (simulated detector output). Rows
  labelled "no" are negatives and are skipped; the window is the event date +- CI_DAYS (5) ("source": "calendar").
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from dataclasses import asdict, dataclass, field
from datetime import date, timedelta
from pathlib import Path

SCHEMA = "perf-event/1"
CI_DAYS = 5
LABELS = ("shift", "transient", "candidate")    # candidate: an unclassified detector boundary (PELT)
EXPAND_OBS = 3                                    # runs a true boundary may be from PELT's (expanded window)
DIRECTIONS = ("slower", "faster")
DEFAULT_DIR = Path(__file__).parent / "perf_events"            # simulated input (labelled CSV), committed
DETECTOR_OUTPUT = Path(__file__).parent / "data/perf/pelt-latest.jsonl"   # perfdetect.py output, not committed


@dataclass
class PerfEvent:
    event_id: str
    case: str
    timer: str
    date: str                       # YYYY-MM-DD, the detector's change point
    label: str                      # shift | transient
    direction: str                  # slower | faster
    window_start: str
    window_end: str
    site: str | None = None
    timer_group: str | None = None  # total | fill | prec | solve | ...
    end_to_end: bool | None = None
    suspect_packages: list[str] = field(default_factory=list)   # [] or ["any"] = no restriction
    solver: str | None = None
    problem: str | None = None
    stats: dict = field(default_factory=dict)
    series: dict = field(default_factory=dict)
    detector: dict = field(default_factory=dict)
    review: dict = field(default_factory=dict)
    note: str = ""
    window_source: str = "calendar"          # tested-runs: start/end are the two runs that bracket the boundary
    expanded_start: str | None = None        # expanded window (tested-runs events), observation dates
    expanded_end: str | None = None

    @property
    def reviewed(self) -> bool:
        return bool(self.review.get("reviewed"))

    def to_json(self) -> dict:
        d = asdict(self)
        d["window"] = {"start": d.pop("window_start"), "end": d.pop("window_end"), "source": d.pop("window_source")}
        for k in ("expanded_start", "expanded_end"):
            if (v := d.pop(k)) is not None:
                d["window"][k] = v
        return {"schema": SCHEMA, **d}

    @classmethod
    def from_json(cls, d: dict) -> "PerfEvent":
        """Validates one JSONL record; raises ValueError with the reason."""
        if d.get("schema") != SCHEMA:
            raise ValueError(f"schema is {d.get('schema')!r}, expected {SCHEMA!r}")
        missing = [k for k in ("event_id", "case", "timer", "date", "label", "direction") if not d.get(k)]
        if missing:
            raise ValueError("missing " + ", ".join(missing))
        if d["label"] not in LABELS:
            raise ValueError(f"label {d['label']!r} not in {LABELS}")
        if d["direction"] not in DIRECTIONS:
            raise ValueError(f"direction {d['direction']!r} not in {DIRECTIONS}")
        day = date.fromisoformat(d["date"][:10])
        w = d.get("window") or {}
        start = date.fromisoformat(w["start"][:10]) if w.get("start") else day - timedelta(days=CI_DAYS)
        end = date.fromisoformat(w["end"][:10]) if w.get("end") else day + timedelta(days=CI_DAYS)
        if not start <= day <= end:
            raise ValueError(f"window {start}..{end} does not contain the date {day}")
        xs, xe = w.get("expanded_start"), w.get("expanded_end")
        if xs and xe and not (xs[:10] <= start.isoformat() and end.isoformat() <= xe[:10]):
            raise ValueError(f"expanded window {xs[:10]}..{xe[:10]} does not contain the window {start}..{end}")
        known = {f for f in cls.__dataclass_fields__} - {"date", "window_start", "window_end", "window_source",
                                                         "expanded_start", "expanded_end"}
        kw = {k: v for k, v in d.items() if k in known}
        return cls(date=day.isoformat(), window_start=start.isoformat(), window_end=end.isoformat(),
                   window_source=w.get("source") or "calendar", expanded_start=xs[:10] if xs else None,
                   expanded_end=xe[:10] if xe else None, **kw)


# ---- reading and writing -------------------------------------------------------------------------------------

def default_paths() -> list[Path]:
    """The detector's latest output when perfdetect.py has produced it, else the simulated input in perf_events/.
    Never both: the two describe the same changes with different windows and would double every incident."""
    if DETECTOR_OUTPUT.exists():
        return [DETECTOR_OUTPUT]
    return sorted(DEFAULT_DIR.glob("*.jsonl"))


def describe_source(paths: list[Path] | Path | None = None) -> str:
    """One line for the model and the user: which event input is in use."""
    ps = default_paths() if paths is None else (sorted(paths.glob("*.jsonl")) if isinstance(paths, Path) and paths.is_dir()
                                               else [paths] if isinstance(paths, Path) else list(paths))
    if ps == [DETECTOR_OUTPUT]:
        prov = DETECTOR_OUTPUT.with_suffix(".json")
        meta = json.loads(prov.read_text()) if prov.exists() else {}
        return (f"Event source: PELT detector output {DETECTOR_OUTPUT.parent.name}/{DETECTOR_OUTPUT.name} (analysis as of "
                f"{(meta.get('analysis_as_of') or '?')[:10]}, ali-perf-data {(meta.get('ali_perf_data_revision') or '?')[:9]}, "
                f"generated {meta.get('generated_at', '?')}).")
    names = ", ".join(p.name for p in ps) or "none"
    sim = " (simulated detector input from the labelled CSV; run perfdetect.py for real PELT candidates)" \
        if all(p.parent == DEFAULT_DIR for p in ps) and ps else ""
    return f"Event source: {names}{sim}."


def load(paths: list[Path] | Path | None = None) -> tuple[list[PerfEvent], list[str]]:
    """Events from JSONL files (default: default_paths()), deduplicated by event_id (the last one wins). Returns
    (events, problems); a bad line is reported, never silently dropped."""
    if paths is None:
        paths = default_paths()
    elif isinstance(paths, Path):
        paths = sorted(paths.glob("*.jsonl")) if paths.is_dir() else [paths]
    events: dict[str, PerfEvent] = {}
    problems: list[str] = []
    for p in paths:
        for n, line in enumerate(Path(p).read_text().splitlines(), 1):
            if not line.strip():
                continue
            try:
                ev = PerfEvent.from_json(json.loads(line))
            except (ValueError, KeyError, TypeError) as exc:
                problems.append(f"{Path(p).name}:{n}: {exc}")
                continue
            events[ev.event_id] = ev
    return sorted(events.values(), key=lambda e: (e.date, e.event_id)), problems


def write_jsonl(events: list[PerfEvent], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(e.to_json(), sort_keys=False) + "\n" for e in events))


# ---- the labelled CSV (label_master.csv) -> events --------------------------------------------------------------

_STAT_RE = {
    "pct": re.compile(r"\bpct ([+-]?\d+(?:\.\d+)?)%"),
    "snr": re.compile(r"\bsnr (\d+(?:\.\d+)?)"),
    "p": re.compile(r"\bp (\d+(?:\.\d+)?(?:e-?\d+)?)\b"),
    "run": re.compile(r"\brun (\d+)\b"),
    "lasts_days": re.compile(r"\blasts (\d+(?:\.\d+)?)"),
}


def _stats(note: str) -> dict:
    out = {}
    for k, rx in _STAT_RE.items():
        found = rx.findall(note or "")
        if found:
            out[k] = float(found[-1]) if k != "run" else int(found[-1])
    return out


def from_label_csv(path: Path, ci_days: int = CI_DAYS) -> list[PerfEvent]:
    """The labelled CSV of the detector work as events: label "shift"/"transient" rows only."""
    events = []
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            if r["label"] not in LABELS or r["direction"] not in DIRECTIONS:
                continue
            day = date.fromisoformat(r["date"][:10])
            labeler = r.get("labeler") or ""
            pk = [p for p in (r.get("suspect_packages") or "").split(";") if p]
            try:
                criteria = json.loads(r["criteria_json"]) if r.get("criteria_json") else {}
            except json.JSONDecodeError:
                criteria = {}
            events.append(PerfEvent(
                event_id=f"{r['case']}|{r['timer']}|{day.isoformat()}",
                case=r["case"], timer=r["timer"], date=day.isoformat(), label=r["label"], direction=r["direction"],
                window_start=(day - timedelta(days=ci_days)).isoformat(),
                window_end=(day + timedelta(days=ci_days)).isoformat(),
                site=None, timer_group=r.get("timer_group") or None,
                end_to_end={"true": True, "false": False}.get((r.get("end_to_end") or "").lower()),
                suspect_packages=[] if pk == ["any"] else pk, solver=r.get("solver") or None,
                problem=r.get("problem") or None, stats=_stats(r.get("note", "")),
                series={"series_id": r.get("series_id"), "idx": int(r["idx"]) if r.get("idx") else None,
                        "end_idx": int(r["end_idx"]) if r.get("end_idx") else None, "data_hash": r.get("data_hash")},
                detector={"name": "label_master", "source": Path(path).name, "criteria": criteria,
                          "window": f"date +- {ci_days} days (no confidence interval in the CSV)"},
                review={"labeler": labeler, "reviewed": "unreviewed" not in labeler},
                note=r.get("note", "")))
    return events


# ---- PELT candidates (model/: flag-performance-changes) -> events ------------------------------------------------

def _plan(path: Path | None) -> dict[str, dict]:
    if not path or not Path(path).exists():
        return {}
    with open(path, newline="") as f:
        return {r["series_id"]: r for r in csv.DictReader(f)}


def from_pelt(events_path: Path, observations_path: Path, plan_path: Path | None = None,
              site: str = "blake.sandia.gov") -> tuple[list[PerfEvent], list[str]]:
    """PELT candidate boundaries as "candidate" events with the tight and expanded investigation windows.

    `observations_path` is the normalized CSV the detector ran on (series_id, case, timer, date, value): the windows
    are observation dates of that series, so the boundary indices must point into exactly that file. A boundary whose
    dates do not match it is reported in the problems, never shifted. `plan_path` (model/data/series_selection.csv)
    adds the timer group, suspect packages, solver and problem. The model/ downloader reads Blake only, hence `site`.
    """
    dates: dict[str, list[str]] = {}
    with open(observations_path, newline="") as f:
        for r in csv.DictReader(f):
            dates.setdefault(str(r["series_id"]), []).append(r["date"][:10])
    plan = _plan(plan_path)
    events, problems = [], []
    for n, line in enumerate(Path(events_path).read_text().splitlines(), 1):
        if not line.strip():
            continue
        try:
            c = json.loads(line)
            sid, i = str(c["series_id"]), int(c["boundary_index"])
            obs = dates.get(sid)
            if obs is None:
                raise ValueError(f"series {sid} is not in {Path(observations_path).name}")
            if not 0 < i < len(obs):
                raise ValueError(f"boundary_index {i} outside series {sid} ({len(obs)} observations)")
            new, old = c["estimated_change_date"][:10], c["previous_observation_date"][:10]
            if (obs[i - 1], obs[i]) != (old, new):
                raise ValueError(f"series {sid} index {i}: observations are {obs[i - 1]}..{obs[i]}, the candidate says "
                                 f"{old}..{new} (different observation snapshot?)")
            if c.get("direction") not in DIRECTIONS:
                raise ValueError(f"direction {c.get('direction')!r}")
            # A true boundary t with |t - i| <= EXPAND_OBS is a change between observations t-1 and t, so the range
            # must run from i-EXPAND_OBS-1 to i+EXPAND_OBS. It stops at the neighbouring detected boundaries: the old
            # segment starts at before_segment_start_index, the new one ends before after_segment_end_index_exclusive.
            lo = max(i - EXPAND_OBS - 1, int(c.get("before_segment_start_index", 0)))
            hi = min(i + EXPAND_OBS, int(c.get("after_segment_end_index_exclusive", len(obs))) - 1)
            meta = plan.get(sid, {})
            pk = [p for p in (meta.get("suspect_packages") or "").split(";") if p]
            events.append(PerfEvent(
                event_id=f"{c['case']}|{c['timer']}|{new}|pelt", case=c["case"], timer=c["timer"], date=new,
                label="candidate", direction=c["direction"], window_start=old, window_end=new,
                window_source="tested-runs", expanded_start=obs[lo], expanded_end=obs[hi], site=site,
                timer_group=meta.get("timer_group") or None,
                end_to_end={"true": True, "false": False}.get((meta.get("end_to_end") or "").lower()),
                suspect_packages=[] if pk == ["any"] else pk, solver=meta.get("solver") or None,
                problem=meta.get("problem") or None,
                stats={"pct": c.get("change_percent"), "median_before": c.get("median_before"),
                       "median_after": c.get("median_after"), "n_before": c.get("observations_before"),
                       "n_after": c.get("observations_after")},
                series={"series_id": sid, "idx": i},
                detector={"name": c.get("detector", "pelt"), "parameters": c.get("parameters"),
                          "mode": c.get("mode"), "status": c.get("status"), "analysis_as_of": c.get("analysis_as_of"),
                          "boundary_index": i, "before_segment_start_index": c.get("before_segment_start_index"),
                          "after_segment_end_index_exclusive": c.get("after_segment_end_index_exclusive"),
                          "source": Path(events_path).name},
                review={"labeler": "pelt", "reviewed": False},
                note="detector candidate: requires evidence; not a confirmed regression or improvement"))
        except (KeyError, ValueError, TypeError, json.JSONDecodeError) as exc:
            problems.append(f"{Path(events_path).name}:{n}: {exc}")
    return events, problems


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("convert", help="labelled CSV -> perf-event/1 JSONL")
    c.add_argument("csv", type=Path)
    c.add_argument("out", type=Path)
    c.add_argument("--ci-days", type=int, default=CI_DAYS)
    pe = sub.add_parser("from-pelt", help="model/ PELT candidates + their observations -> perf-event/1 JSONL")
    pe.add_argument("events", type=Path)
    pe.add_argument("observations", type=Path)
    pe.add_argument("out", type=Path)
    pe.add_argument("--plan", type=Path, default=Path(__file__).parent / "model/data/series_selection.csv")
    pe.add_argument("--site", default="blake.sandia.gov")
    v = sub.add_parser("check", help="validate JSONL files")
    v.add_argument("paths", type=Path, nargs="*")
    args = p.parse_args(argv)
    if args.cmd == "convert":
        events = from_label_csv(args.csv, args.ci_days)
        write_jsonl(events, args.out)
        by = {}
        for e in events:
            by[(e.label, e.direction)] = by.get((e.label, e.direction), 0) + 1
        print(f"wrote {len(events)} events to {args.out}: " + ", ".join(f"{k[0]} {k[1]} {n}" for k, n in sorted(by.items())))
        return 0
    if args.cmd == "from-pelt":
        events, problems = from_pelt(args.events, args.observations, args.plan, args.site)
        write_jsonl(events, args.out)
        n = {d: sum(e.direction == d for e in events) for d in DIRECTIONS}
        print(f"wrote {len(events)} candidate events to {args.out} ({n['slower']} slower, {n['faster']} faster)"
              + (f"; {len(problems)} candidates skipped:" if problems else ""))
        for pr in problems:
            print("  " + pr)
        return 1 if problems else 0
    events, problems = load(args.paths or None)
    print(f"{len(events)} valid events" + (f"; {len(problems)} problems:" if problems else ""))
    for pr in problems:
        print("  " + pr)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
