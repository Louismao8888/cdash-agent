"""Download public Blake nightly JSON and normalize selected runtime series."""
import argparse
import json
import subprocess
from pathlib import Path
import numpy as np
import pandas as pd
from .labeling import dataset_hash
from .workflow import validate_reference
from .events import validate_series

REPOSITORY = 'https://github.com/sandialabs/ali-perf-data.git'


def download(cache):
    """Create a sparse, shallow checkout; existing cache stays pinned until removed."""
    cache = Path(cache).resolve()
    if not cache.exists():
        subprocess.run(['git', 'clone', '--depth', '1', '--filter=blob:none',
                        '--no-checkout', REPOSITORY, str(cache)], check=True)
        subprocess.run(['git', '-C', str(cache), 'sparse-checkout', 'set', '--no-cone',
                        '/ali/blake_nightly_data/ctest-*.json'], check=True)
        subprocess.run(['git', '-C', str(cache), 'checkout'], check=True)
    if not (cache / '.git').exists():
        raise ValueError('Cache must be a checkout created by this downloader')
    origin = subprocess.check_output(['git', '-C', str(cache), 'remote', 'get-url', 'origin'], text=True).strip()
    if origin != REPOSITORY:
        raise ValueError('Cache is not the expected Sandia repository')
    revision = subprocess.check_output(['git', '-C', str(cache), 'rev-parse', 'HEAD'], text=True).strip()
    return cache / 'ali/blake_nightly_data', revision


def normalize(source, plan, labels=None):
    """Match the original loader: passed runs, raw timer keys, stable date order."""
    plan = plan.copy()
    plan['series_id'] = plan.series_id.astype(str)
    if plan.series_id.duplicated().any():
        raise ValueError('Duplicate series IDs in selection plan')
    records = {r.series_id: [] for r in plan.itertuples()}
    files = sorted(Path(source).glob('ctest-*.json'))
    if not files:
        raise ValueError(f'No ctest JSON files found in {source}')
    for path in files:
        document = json.loads(path.read_text())
        for row in plan.itertuples():
            run = document.get(row.case, {})
            value = run.get('timers', {}).get(row.raw_timer)
            if run.get('passed') is True and value is not None:
                records[row.series_id].append(dict(
                    date=pd.to_datetime(str(run['date']), format='%Y%m%d'), value=value))
    if labels is not None:
        labels = labels.copy()
        labels['series_id'] = labels.series_id.astype(str)
        if set(labels.series_id) != set(plan.series_id):
            raise ValueError('Reference mode requires exactly the labeled selection IDs')
    result = {}
    for row in plan.itertuples():
        if not records[row.series_id]:
            raise ValueError(f'No passed timer observations for series {row.series_id}')
        frame = pd.DataFrame(records[row.series_id]).sort_values('date', kind='stable').reset_index(drop=True)
        if not np.isfinite(frame.value).all() or (frame.value <= 0).any():
            raise ValueError(f'Invalid runtime in series {row.series_id}')
        if labels is not None:
            g = labels.loc[labels.series_id == row.series_id]
            if g.data_hash.nunique() != 1:
                raise ValueError('Reference must specify one snapshot hash per series')
            match = next((n for n in range(int(g.idx.max()) + 1, len(frame) + 1)
                          if dataset_hash(frame.iloc[:n]) == g.data_hash.iloc[0]), None)
            if match is None:
                raise ValueError(f'Series {row.series_id}: cannot reproduce labeled snapshot; source history may differ')
            frame = frame.iloc[:match].copy()
        frame['series_id'] = row.series_id
        frame['case'] = row.case
        frame['timer'] = row.timer
        result[row.series_id] = validate_series(frame)
    if labels is not None:
        validate_reference(labels, result)
    return pd.concat(result.values(), ignore_index=True)[['series_id', 'case', 'timer', 'date', 'value']]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', required=True)
    parser.add_argument('--labels', help='Required for reference mode')
    parser.add_argument('--mode', choices=['reference', 'latest'], default='reference')
    parser.add_argument('--cache', default='.sandia-data-cache')
    parser.add_argument('--source-dir', help='Use existing Blake JSON directory instead of downloading')
    parser.add_argument('--output', required=True)
    parser.add_argument('--overwrite', action='store_true')
    args = parser.parse_args()
    output = Path(args.output)
    provenance = output.with_suffix(output.suffix + '.source.json')
    protected = [Path(args.plan).resolve()]
    if args.labels:
        protected.append(Path(args.labels).resolve())
    if output.resolve() in protected or provenance.resolve() in protected:
        parser.error('Output cannot replace plan or labels')
    if (output.exists() or provenance.exists()) and not args.overwrite:
        parser.error('Output exists; choose another filename or use --overwrite')
    if args.mode == 'reference' and not args.labels:
        parser.error('--labels is required in reference mode')
    plan = pd.read_csv(args.plan)
    plan = plan.loc[plan.priority == 'required']
    labels = pd.read_csv(args.labels) if args.mode == 'reference' else None
    source, revision = (Path(args.source_dir), None) if args.source_dir else download(args.cache)
    frame = normalize(source, plan, labels)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + '.tmp')
    frame.to_csv(temporary, index=False, float_format='%.17g')
    temporary.replace(output)
    provenance.write_text(json.dumps(dict(repository=REPOSITORY, revision=revision,
        local_source=str(source.resolve()), mode=args.mode, observations=len(frame),
        series=frame.series_id.nunique()), indent=2))
    print(f'Wrote {len(frame)} observations across {frame.series_id.nunique()} series to {output}')
    print('Reference snapshots verified.' if labels is not None else 'Latest data: do not replay old labels against this file.')


if __name__ == '__main__':
    main()
