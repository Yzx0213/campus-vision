"""Rank the entire gallery with a soft temporal prior. No identity labels are used at inference."""
from __future__ import annotations
import numpy as np

def interval_gap(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Signed gap in seconds. Negative values indicate an overlap."""
    x, y = [np.asarray(v,dtype=float).reshape(-1,2) for v in (a,b)]
    if any((not np.isfinite(t).all() or np.any(t[:,0]>t[:,1])) for t in (x,y)):
        raise ValueError('Expected finite ordered intervals')
    return np.maximum(x[:,None,0]-y[None,:,1],y[None,:,0]-x[:,None,1])

def time_scores(a, b, *, overlap, median_gap_sec, width_sec):
    """A bounded soft bonus. Shortened tracklets may overestimate travel time."""
    gap=interval_gap(a,b)
    if not np.isfinite(width_sec) or width_sec<=0 or not np.isfinite(median_gap_sec):
        raise ValueError('Invalid prior')
    deviation=np.maximum(gap,0) if overlap else np.abs(gap-median_gap_sec)
    return 1.0/(1.0+(deviation/width_sec)**2)

def rerank(appearance, first, second, *, weight, prior):
    """Combine cosine similarity with time for offline search, retaining every candidate."""
    sim=np.asarray(appearance)
    time=time_scores(first,second,**prior)
    if sim.shape!=time.shape or sim.ndim!=2 or not np.isfinite(sim).all():
        raise ValueError('Similarity and time dimensions disagree')
    if not (0<=weight<=1):
        raise ValueError('Use a bounded weight')
    return sim.copy() if not weight else sim+weight*time
