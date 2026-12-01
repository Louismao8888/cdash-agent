"""Run the team's change-point detector (model/) on the latest Sandia data and hand its candidates to the agent.

    python perfdetect.py                         # latest Blake data -> data/perf/pelt-latest.jsonl
    python perfdetect.py --source-dir DIR        # an existing ali/blake_nightly_data directory, no download
    python perfdetect.py --model-python PATH     # an interpreter with model/ installed

Three steps, each a separate program, so the agent's own environment stays free of numpy/scipy/ruptures (model/ has
its own dependency declaration; install it once with
    python3 -m venv model/.venv && model/.venv/bin/pip install -e ./model ):
1. prepare-sandia-observations --mode latest (model/): a fresh sparse download of Blake's ctest-*.json into a
   temporary cache (model/'s own cache stays pinned to its first revision on purpose), passed runs of the plan's
   series only.
2. flag-performance-changes (model/) with the selected configuration model/config/pelt.json.
3. perfevents.from_pelt: one "candidate" event per boundary with the investigation windows of the team's policy.
The agent reads data/perf/pelt-latest.jsonl by default (perfevents.default_paths); data/perf/pelt-latest.json records
the ali-perf-data revision, the analysis date and the counts.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import perfevents

ROOT = Path(__file__).parent
MODEL = ROOT / "model"
OUT_DIR = perfevents.DETECTOR_OUTPUT.parent
DEFAULT_PYTHON = MODEL / ".venv" / "bin" / "python"
INSTALL_HINT = "python3 -m venv model/.venv && model/.venv/bin/pip install -e ./model"


class DetectorError(RuntimeError):
    pass


def _run(python: Path, module: str, args: list[str], log) -> None:
    cmd = [str(python), "-m", module, *args]
    log(f"[perfdetect] {module} {' '.join(args[:2])} ...")
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=1800)
    if p.returncode != 0:
        raise DetectorError(f"{module} failed ({p.returncode}): {(p.stderr or p.stdout).strip()[-1500:]}")
    for line in (p.stdout or "").strip().splitlines()[-3:]:
        log(f"[perfdetect]   {line}")


def run(model_python: Path = DEFAULT_PYTHON, source_dir: Path | None = None, out_dir: Path = OUT_DIR,
        log=print) -> dict:
    """Runs the three steps; returns the provenance record (also written next to the events)."""
    model_python = Path(model_python)
    if not model_python.exists():
        raise DetectorError(f"no model/ environment at {model_python}; install it with: {INSTALL_HINT}")
    out_dir.mkdir(parents=True, exist_ok=True)
    obs, raw = out_dir / "observations-latest.csv", out_dir / "pelt-raw-latest.jsonl"
    events_out = out_dir / perfevents.DETECTOR_OUTPUT.name
    with tempfile.TemporaryDirectory(prefix="sandia-", dir=out_dir) as tmp:
        prep = ["--plan", str(MODEL / "data/series_selection.csv"), "--mode", "latest", "--output", str(obs),
                "--overwrite"]
        prep += ["--source-dir", str(source_dir)] if source_dir else ["--cache", str(Path(tmp) / "cache")]
        _run(model_python, "performance_model.sandia_data", prep, log)
        _run(model_python, "performance_model.cli", ["--input", str(obs), "--config", str(MODEL / "config/pelt.json"),
                                                     "--output", str(raw), "--overwrite"], log)
    events, problems = perfevents.from_pelt(raw, obs, MODEL / "data/series_selection.csv")
    if problems:
        raise DetectorError("PELT candidates do not match their observations: " + "; ".join(problems[:5]))
    tmp_out = events_out.with_suffix(".jsonl.tmp")
    perfevents.write_jsonl(events, tmp_out)
    tmp_out.replace(events_out)             # the agent never sees a half-written file
    source = json.loads((obs.parent / (obs.name + ".source.json")).read_text())
    prov = {"generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "detector": "pelt", "config": json.loads((MODEL / "config/pelt.json").read_text()),
            "ali_perf_data_revision": source.get("revision"), "observations": source.get("observations"),
            "series": source.get("series"), "analysis_as_of": max((e.detector.get("analysis_as_of") or "" for e in events),
                                                                  default=None),
            "candidates": len(events), "slower": sum(e.direction == "slower" for e in events),
            "faster": sum(e.direction == "faster" for e in events), "events": str(events_out.relative_to(ROOT))
            if events_out.is_relative_to(ROOT) else str(events_out)}
    (out_dir / (events_out.stem + ".json")).write_text(json.dumps(prov, indent=2) + "\n")
    log(f"[perfdetect] {len(events)} candidates ({prov['slower']} slower, {prov['faster']} faster) -> {events_out}")
    return prov


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model-python", type=Path, default=Path(os.environ.get("MODEL_PYTHON", DEFAULT_PYTHON)),
                   help=f"interpreter with model/ installed (default {DEFAULT_PYTHON.relative_to(ROOT)}, or $MODEL_PYTHON)")
    p.add_argument("--source-dir", type=Path, help="existing ali/blake_nightly_data directory instead of downloading")
    p.add_argument("--out-dir", type=Path, default=OUT_DIR)
    args = p.parse_args(argv)
    try:
        run(args.model_python, args.source_dir, args.out_dir)
    except DetectorError as exc:
        print(f"perfdetect: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
