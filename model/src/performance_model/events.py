"""Normalized table -> offline candidate events; no ingestion or agent integration."""
from dataclasses import asdict
import numpy as np
import pandas as pd
from .pelt import PeltConfig,pelt_chgpts

COLUMNS=['series_id','case','timer','date','value']
def validate_series(frame):
    if not set(COLUMNS)<=set(frame):raise ValueError(f'Required input columns: {COLUMNS}')
    data=frame.copy()
    if data[COLUMNS].isna().any().any():raise ValueError('Missing series identity, date or value')
    if len(data[['series_id','case','timer']].drop_duplicates())!=1:raise ValueError('Expected exactly one case-timer series')
    data['date']=pd.to_datetime(data['date'],errors='raise')
    data['value']=pd.to_numeric(data['value'],errors='raise')
    if not np.isfinite(data.value).all() or (data.value<=0).any():raise ValueError('Runtime values must be finite and positive')
    if not data.date.is_monotonic_increasing:raise ValueError('Observations must be chronological; sort upstream explicitly')
    if data.date.duplicated().any():raise ValueError('Duplicate timestamps require upstream disambiguation')
    return data.reset_index(drop=True)

def flag_series(frame,config=None):
    """Return candidate boundaries, not confirmed regressions or causal conclusions.

    Entire supplied history is used. A later rerun can revise these boundaries.
    Preserve the input snapshot/hash to deduplicate across scheduled runs.
    """
    config=config or PeltConfig()
    data=validate_series(frame)
    if data.empty:return []
    y=np.log(data.value.to_numpy(dtype=float))
    boundaries=pelt_chgpts(y,**asdict(config))
    events=[];n=len(y)
    for j,index in enumerate(boundaries[1:],1):
        left=boundaries[j-1];right=boundaries[j+1] if j+1<len(boundaries) else n
        before=float(np.median(y[left:index]));after=float(np.median(y[index:right]))
        delta=after-before
        pct=float(np.expm1(delta)*100) if delta<700 else None
        events.append(dict(schema_version=1,series_id=str(data.series_id.iloc[0]),case=str(data.case.iloc[0]),timer=str(data.timer.iloc[0]),
            boundary_index=int(index),estimated_change_date=data.date.iloc[index].isoformat(),
            previous_observation_date=data.date.iloc[index-1].isoformat(),
            analysis_as_of=data.date.iloc[-1].isoformat(),
            direction='slower' if delta>0 else 'faster' if delta<0 else 'unchanged',
            median_before=float(np.exp(before)),median_after=float(np.exp(after)),change_percent=pct,
            before_segment_start_index=int(left),after_segment_end_index_exclusive=int(right),
            observations_before=int(index-left),observations_after=int(right-index),
            detector='pelt',parameters=asdict(config),status='candidate',mode='offline'))
    return events
