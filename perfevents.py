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

Until the detector is in this repository, `python perfevents.py convert label_master.csv OUT.jsonl` turns the
labelled CSV into this format (simulated detector output). Rows labelled "no" are negatives and are skipped; the
change-point window is the event date +- CI_DAYS (5) because the CSV has no confidence interval.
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
LABELS = ("shift", "transient")
DIRECTIONS = ("slower", "faster")
DEFAULT_DIR = Path(__file__).parent / "perf_events"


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

    @property
    def reviewed(self) -> bool:
        return bool(self.review.get("reviewed"))

    def to_json(self) -> dict:
        d = asdict(self)
        d["window"] = {"start": d.pop("window_start"), "end": d.pop("window_end")}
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
        known = {f for f in cls.__dataclass_fields__} - {"date", "window_start", "window_end"}
        kw = {k: v for k, v in d.items() if k in known}
        return cls(date=day.isoformat(), window_start=start.isoformat(), window_end=end.isoformat(), **kw)


# ---- reading and writing -------------------------------------------------------------------------------------

def load(paths: list[Path] | Path | None = None) -> tuple[list[PerfEvent], list[str]]:
    """Events from JSONL files (default: every *.jsonl in perf_events/), deduplicated by event_id (the last
    one wins). Returns (events, problems); a bad line is reported, never silently dropped."""
    if paths is None:
        paths = sorted(DEFAULT_DIR.glob("*.jsonl"))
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


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("convert", help="labelled CSV -> perf-event/1 JSONL")
    c.add_argument("csv", type=Path)
    c.add_argument("out", type=Path)
    c.add_argument("--ci-days", type=int, default=CI_DAYS)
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
    events, problems = load(args.paths or None)
    print(f"{len(events)} valid events" + (f"; {len(problems)} problems:" if problems else ""))
    for pr in problems:
        print("  " + pr)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
