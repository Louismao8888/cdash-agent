"""Human-labeling suggestions, independent of detector tuning and Isolation Forest.
Corrected duration counting; suggestions are not automatically accepted labels.
"""
from dataclasses import dataclass,asdict
import hashlib
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu


@dataclass(frozen=True)
class LabelCriteria:
    min_pct: float = 3.0
    min_snr: float = 3.0
    p_cutoff: float = 0.01
    window: int = 15
    min_window: int = 4
    min_run: int = 3
    persistence: int = 10
    smooth: int = 5
    return_runs: int = 3
    sigma_floor: float = 0.001
    max_iterations: int = 5


def robust_sigma(y):
    d = np.diff(y)
    return 1.4826 * np.median(np.abs(d - np.median(d))) / np.sqrt(2)


def level_duration(y, i, before, after, smooth=5, return_runs=3):
    """Trailing odd-width median, midpoint return, with lag-adjusted boundary.

    Exact on clean rectangular bursts of length >= smooth. Not exact on noisy
    or gradual returns; inspect raw windows. Unestablished levels return zero.
    """
    if smooth < 1 or smooth % 2 != 1:
        raise ValueError('smooth must be positive and odd')
    midpoint, up = (before + after) / 2, after > before
    sm = pd.Series(np.asarray(y)[i:]).rolling(smooth, min_periods=smooth).median().to_numpy()
    reached, back = False, 0
    for k in range(smooth - 1, len(sm)):
        on_new = sm[k] > midpoint if up else sm[k] < midpoint
        if on_new:
            reached, back = True, 0
        elif reached:
            back += 1
            if back >= return_runs:
                return max(0, k - (return_runs - 1) - smooth // 2), False
    return (len(y) - i, True) if reached else (0, True)


def suggest_one(y, i, previous, following, sigma, criteria):
    c = criteria
    pre = y[max(previous, i-c.window):i]
    post = y[i:min(following, i+c.window)]
    base = dict(pct=np.nan, snr=np.nan, p=np.nan, run=0, lasts=np.nan,
                suggestion='check', suggested_direction='', reason='insufficient neighboring data')
    if min(len(pre), len(post)) < c.min_window:
        return base
    before, after = float(np.median(pre)), float(np.median(post))
    delta = after-before
    pct, snr = 100*np.expm1(delta), abs(delta)/sigma
    p = float(mannwhitneyu(pre, post, alternative='two-sided').pvalue)
    side = post > (before+after)/2 if delta > 0 else post < (before+after)/2
    best = run = 0
    for v in side:
        run = run+1 if v else 0
        best = max(best,run)
    lasts, at_end = level_duration(y,i,before,after,c.smooth,c.return_runs)
    fails = []
    if abs(pct) < c.min_pct: fails.append('size')
    if snr < c.min_snr: fails.append('noise')
    if p >= c.p_cutoff: fails.append('rank-test')
    if fails:
        label = 'check' if abs(pct) >= 3*c.min_pct and best >= c.min_run else 'no'
        reason = 'failed: '+', '.join(fails)
    elif best < c.min_run:
        label,reason='no','insufficient consecutive support'
    elif lasts == 0 or (at_end and lasts < c.persistence):
        label,reason='check','new level unestablished or persistence censored'
    elif lasts < c.persistence:
        label,reason='transient',f'returns after approximately {lasts} observations'
    else:
        label,reason='shift',f'persists for approximately {lasts} observations'
    if label in ('shift','no') and .7*c.min_pct <= abs(pct) <= 1.5*c.min_pct:
        label,reason='check','borderline size; '+reason
    return dict(pct=pct,snr=snr,p=p,run=best,lasts=lasts,suggestion=label,
                suggested_direction='slower' if delta>0 else 'faster',reason=reason,
                before_start=max(previous,i-c.window),after_end=min(following,i+c.window))


def suggest_candidates(y, indices, criteria=LabelCriteria()):
    """Neighbor-bounded suggestions; no manual decision is overwritten."""
    y=np.asarray(y,dtype=float)
    indices=sorted(set(map(int,indices)))
    if not np.isfinite(y).all() or any(i<=0 or i>=len(y) for i in indices):
        raise ValueError('Invalid values or candidate indices')
    sigma=max(float(robust_sigma(y)),criteria.sigma_floor)
    bounds=indices.copy()
    converged=False
    for _ in range(criteria.max_iterations):
        result={i:suggest_one(y,i,max([b for b in bounds if b<i],default=0),
                             min([b for b in bounds if b>i],default=len(y)),sigma,criteria)
                for i in indices}
        new_bounds=[i for i in indices if result[i]['suggestion']!='no']
        if new_bounds==bounds:
            converged=True;break
        bounds=new_bounds
    # Same proposed policy as teammate: identify the return boundary of a burst.
    kept=[i for i in indices if result[i]['suggestion']!='no']
    for a,b in zip(kept,kept[1:]):
        ra,rb=result[a],result[b]
        if not np.isfinite(ra['pct']) or not np.isfinite(rb['pct']):continue
        da,db=np.log1p(ra['pct']/100),np.log1p(rb['pct']/100)
        undoes=abs(da+db)<.35*max(abs(da),abs(db))
        if ra['suggestion']=='transient' and rb['suggestion'] in ('shift','check') and undoes and b-a<=2*criteria.persistence:
            rb['suggestion']='transient';rb['reason']=f'return of burst starting at {a}'
    return pd.DataFrame([dict(idx=i,**result[i],suggestion_converged=converged) for i in indices])


def dataset_hash(data):
    values=data[['date','value']].copy()
    return hashlib.sha256(values.to_csv(index=False,float_format='%.17g').encode()).hexdigest()
