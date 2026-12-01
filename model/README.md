# Labeling and PELT model component

This component lives in the `model/` subtree of the agent repository.
Keep its packaging independent from the root application's dependency declaration;
install it with `python -m pip install -e ./model` from the repository root.
The root agent dependencies remain separate.

## Scope

1. Select representative case–timer series (`data/series_selection.csv`).
2. Review candidates with `notebooks/Labeling.ipynb` and save human decisions.
3. Preserve final reference labels (`data/label_master.csv`) and criteria/provenance.
4. Run the selected PELT configuration on normalized observations and flag candidate boundaries.

GitHub/commit investigation, agent consumption, scheduling, stateful
alert deduplication and full hyperparameter experiments are deliberately outside this component.

## Install

From this `model/` directory:

```sh
python -m pip install -e ".[labeling]"
python -m unittest discover -s tests -v
```

Runtime dependencies are numpy, pandas, scipy and pinned ruptures 1.1.10. Plotly,
ipywidgets and ipykernel are needed only for human labeling (`.[labeling]`); matplotlib only
for `notebooks/Model_Selection.ipynb` (`.[evaluation]`). There is no sklearn,
Isolation Forest, CUSUM, Sandia helper-library, or absolute author-path dependency.

## Download Sandia data

Git must be installed and the first download needs internet access. From the repository root:

```sh
prepare-sandia-observations --plan model/data/series_selection.csv --labels model/data/label_master.csv --cache model/.sandia-data-cache --output model/observations.csv
```

The downloader sparsely checks out only Blake `ctest-*.json` from the public
https://github.com/sandialabs/ali-perf-data repository. Only passed runs with the selected
raw timer are included, matching the original labeling loader. Reference mode (default)
finds exact chronological prefixes matching all label hashes, then checks label dates
and indices. A mismatch stops execution rather than changing labels.

The labeling notebook runs this step automatically if its observations.csv is absent.
Existing observations are never refreshed silently. The Git cache is pinned at its first
downloaded revision; use a new cache directory for a fresh download. A `.source.json`
sidecar records revision and mode. Cache and generated observations are ignored by Git.

For current data use `--mode latest`, omit `--labels`, and choose a separate output
filename. Latest mode includes all available passed observations for the nine required
series; it does not apply the planning period strings as date filters. Old label indices
must not be applied to this output. For an existing checkout, `--source-dir PATH` can
point directly to `ali/blake_nightly_data` without any network download.

## Input contract

The downloader supplies a normalized CSV/table; alternatively supply one with `series_id,case,timer,date,value`. Each row is one
valid observation; values are positive runtime in seconds, NOT log values. Within
each series, dates must be chronological and unambiguous. Do not concatenate different
case/timer streams. Keep snapshots/version identifiers so reference labels remain aligned.

This component validates rather than silently drops, sorts or fills invalid observations.
For existing reference hash checks, preserve full numeric precision when exporting CSV
(e.g. pandas float_format="%.17g"); the reader uses round-trip float parsing.
Preserve additional metadata in the upstream system as needed; the component does not fetch it.

## Human labeling

Open `notebooks/Labeling.ipynb`, set `OBSERVATIONS_PATH`, and run the cells.
The required series are selected from the plan. The default candidate replay uses
POSITIONS from the supplied final label file, verifies its data hashes and does not
pre-fill final decisions. To propose candidates for new data, set
`USE_FINAL_REFERENCE_CANDIDATES=False`. Loose PELT is then unioned with optional
`EXTRA_CANDIDATES_PATH` (normalized GLR positions: series_id,idx), with exact deduplication
and no +/-3 merging. Full-series inspection and manual candidate additions remain required.
The original final candidate protocol was GLR union loose PELT; do not describe
PELT-only proposals as an exact recreation if external GLR positions were not supplied.

The notebook is LABELING ONLY: no tuning sweeps, detector scoring, or agent calls.
Suggestions use config/labeling.json and corrected duration counting, but are not
accepted automatically. Review noisy returns, intermediate regimes and short tails
manually. Decisions: shift, transient, no, uncertain; record direction and rationale.
Each explicit save writes data/new_human_labels.csv, atomically. It never overwrites
data/label_master.csv. To resume another file, set RESUME_PATH explicitly.

The plan corrects the legacy first case's unverified physics to `unknown`; it is still
an assembly timer. Preconditioner plans start January 2025 because earlier timer values
were missing. Package names in the plan are investigation hints, not established causes.

## Flag candidate changes

Use the committed selected configuration, rather than defaults from an old notebook:

```sh
flag-performance-changes --input observations.csv --config config/pelt.json --output events.jsonl
```

Add `--direction slower` to emit only slowdown candidates. Both directions are emitted
by default so improvements remain available for context. Existing output files require
an explicit --overwrite; observation/configuration files cannot be overwritten.

The selected setting is L1, c=1.0, min_size=7, sigma_floor=0.001, jump=1.
Runtime is log-transformed exactly once. Penalty scaling and segmentation match the
provided pelt_model.py. A leading boundary 0 is NOT an event; trailing n is discarded.

Output is one JSON object per candidate: case/timer identity, first new-segment index
and estimated date, preceding observation date, segment medians/counts, percentage
change, direction, parameters and analysis-as-of date. Segment summaries use medians
of log values, exponentiated. This is a generic output boundary, not an implementation
of the agent's existing `perf-event/1` input API in `../perfevents.py`.
An explicit adapter is still needed before sending these outputs to the agent;
this submission does not change its existing label-based event input.

PELT is OFFLINE here: future appended measurements can move a historical boundary.
analysis_as_of is not an alarm timestamp, and a candidate is not a confirmed regression
or causal attribution. The full adjacent segments are used for summary estimates.

## What to commit

Commit this code, the cleared labeling notebook, plan, final labels, manifest,
configuration, dependency declaration, tests and MODEL_CARD.md. Do not commit a .venv,
raw nightly data, notebook outputs, backup notebooks, local paths, caches or tuning
result sprawl. Keep the full research/tuning notebooks outside the runtime path;
archive them separately if desired.

The imported label CSV is byte-for-byte preserved. Its original labeler text still
marks 134/190 rows unreviewed. The user requested treating all labels as reviewed for
experiments; that assumption is recorded separately in data/manifest.json, not used to
rewrite provenance. Reconcile the metadata before calling the dataset independently
human-verified or publishing it externally.
