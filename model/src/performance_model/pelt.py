"""Validated wrapper preserving the supplied PELT algorithm and penalty formula."""
from dataclasses import dataclass
import math
import numpy as np
import ruptures as rpt

@dataclass(frozen=True)
class PeltConfig:
    model: str = 'l1'
    c: float = 1.0
    min_size: int = 7
    sigma_floor: float = 1e-3
    def __post_init__(self):
        if self.model not in ('l1','l2'):raise ValueError('model must be l1 or l2')
        if isinstance(self.min_size,bool) or not isinstance(self.min_size,int) or self.min_size<2:
            raise ValueError('min_size must be an integer >=2')
        if isinstance(self.c,bool) or not math.isfinite(self.c) or self.c<=0:raise ValueError('c must be finite and positive')
        if not math.isfinite(self.sigma_floor) or self.sigma_floor<=0:raise ValueError('sigma_floor must be finite and positive')

def robust_sigma(y):
    d=np.diff(y)
    return float(1.4826*np.median(np.abs(d-np.median(d)))/np.sqrt(2))

def pelt_chgpts(y,c=1.0,min_size=7,sigma_floor=1e-3,model='l1'):
    """Input is already log-transformed. Leading 0 is a regime boundary, not an event."""
    cfg=PeltConfig(model=model,c=c,min_size=min_size,sigma_floor=sigma_floor)
    y=np.asarray(y,dtype=float)
    if y.ndim!=1 or not np.isfinite(y).all():raise ValueError('Expected finite one-dimensional log measurements')
    n=len(y)
    if n<2*cfg.min_size:return [0]
    s=max(robust_sigma(y),cfg.sigma_floor)
    penalty=cfg.c*2*(s**2 if cfg.model=='l2' else s)*np.log(n)
    # Retain jump=1 and the original penalty; no new outlier filtering.
    boundaries=rpt.Pelt(model=cfg.model,min_size=cfg.min_size,jump=1).fit(y.reshape(-1,1)).predict(pen=penalty)
    return [0]+[int(i) for i in boundaries[:-1]]
