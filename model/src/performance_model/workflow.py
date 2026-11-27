"""Selection, candidate generation and reference validation on normalized data."""
import numpy as np
import pandas as pd
from .events import validate_series
from .pelt import pelt_chgpts
from .labeling import dataset_hash

def selected_series(observations,plan):
    needed={'series_id','case','timer','date','value'}
    if not needed<=set(observations):raise ValueError(f'Normalized input requires {needed}')
    observations=observations.copy();observations['series_id']=observations.series_id.astype(str)
    plan=plan.copy();plan['series_id']=plan.series_id.astype(str)
    result={}
    for row in plan.itertuples():
        frame=observations.loc[observations.series_id==row.series_id]
        if frame.empty:continue
        frame=validate_series(frame)
        if frame.case.iloc[0]!=row.case or frame.timer.iloc[0]!=row.timer:raise ValueError('Series ID conflicts with selection metadata')
        result[row.series_id]=frame
    if not result:raise ValueError('No selected series in normalized input')
    return result

def validate_reference(labels,series):
    for sid,g in labels.groupby('series_id'):
        sid=str(sid)
        if sid not in series:continue
        data=series[sid]
        if not (g.data_hash==dataset_hash(data[['date','value']])).all():raise ValueError(f'{sid}: reference snapshot differs')
        if g['idx'].duplicated().any():raise ValueError('Duplicate annotated indices')
        for row in g.itertuples():
            if not 0<int(row.idx)<len(data) or pd.Timestamp(row.date)!=data.date.iloc[int(row.idx)]:raise ValueError('Label index/date mismatch')
            if row.label not in ('shift','transient','no','uncertain'):raise ValueError('Invalid label category')
            if row.label in ('shift','transient') and row.direction not in ('slower','faster'):raise ValueError('Missing label direction')

def propose_candidates(data,extra_indices=()):
    """GLR candidates may be supplied externally; exact union, no ±3 merging."""
    data=validate_series(data)
    candidates=set(pelt_chgpts(np.log(data.value.to_numpy()),model='l1',c=1.,min_size=3)[1:])
    candidates.update(int(i) for i in extra_indices)
    if any(i<=0 or i>=len(data) for i in candidates):raise ValueError('Candidate outside series')
    return sorted(candidates)
