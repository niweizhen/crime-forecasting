"""Numerical examples for the design, not a model runner. Requires NumPy.
The last axis is space. Weights are [scenario, grid, RD]. Time is oldest first.
All examples are synthetic. Run directly to check the equations and dictionary.
"""
from pathlib import Path
from collections import Counter
import csv
import numpy as np


def features(history):
    """Current frame plus its 56 predecessors, complete data only."""
    x = np.asarray(history, dtype=float)
    if len(x) != 57 or not np.isfinite(x).all() or (x < 0).any():
        raise ValueError("expected 57 consecutive frames of finite nonnegative counts")
    b = x[:56].mean(axis=0)
    d = x[-15:-1].mean(axis=0) - b
    level = b + d / 2
    half = (x[:56:2].mean(axis=0) - level) / 2
    week = (x[:56:14].mean(axis=0) - level - half) / 3
    return dict(x12=x[-1], s24=x[-2:].sum(axis=0), m3=x[-6:].mean(axis=0),
                b28=b, d7=d, half=half, week=week, err=x[-1] - (level + half + week))


def allocate(area, building, road):
    """Each input is a nonnegative grid-by-RD intersection measure."""
    area, building, road = [np.asarray(m, dtype=float) for m in (area,building,road)]
    for m in (area,building,road):
        if m.shape != area.shape or not np.isfinite(m).all() or np.any(m < 0):
            raise ValueError("invalid intersection measures")
        if np.any(m[area == 0] != 0):
            raise ValueError("auxiliary mass outside positive intersections")
    if np.any(area.sum(axis=0) == 0):
        raise ValueError("separate unmapped RDs before allocation")
    wa = area / area.sum(axis=0)
    weights = [wa]
    for aux in (building, road):
        mass = aux.sum(axis=0)
        share = np.divide(aux, mass, out=wa.copy(), where=mass>0)
        weights.append((wa+share)/2)
    return np.stack(weights)


def ring_mean(values, valid, radius):
    """Small 2D reference. Only for checking the sparse spatial operator."""
    y = np.zeros_like(values,dtype=float)
    ok = np.zeros_like(valid,dtype=bool)
    i,j = np.indices(y.shape)
    for row,col in np.ndindex(y.shape):
        ring = np.maximum(abs(i-row),abs(j-col)) == radius
        keep = ring & valid
        if keep.sum() >= 4*radius:
            ok[row,col] = True
            y[row,col] = values[keep].mean()
    return y,ok


if __name__ == "__main__":
    x = np.full(57,2.0)
    x[-1] = 5
    f = features(x)
    np.testing.assert_allclose([f[k] for k in ("b28","d7","half","week","err")],[2,0,0,0,3])
    x = np.zeros(57)
    x[-1] = 1
    assert features(x)["err"] == 1
    x = np.arange(57,dtype=float)
    f = features(x)
    np.testing.assert_allclose([f["b28"], f["d7"], f["s24"], f["m3"]],[27.5,21,111,53.5])
    np.testing.assert_allclose(f["week"],(21-38-f["half"])/3)
    np.testing.assert_allclose(f["half"],(27-38)/2)
    w = allocate([[1],[1]],[[9],[1]],[[3],[7]])
    np.testing.assert_allclose(w.sum(axis=1),1)
    np.testing.assert_allclose(w[:,0,0],[.5,.7,.4])
    fallback = allocate([[1],[1]],[[0],[0]],[[0],[0]])
    np.testing.assert_allclose(fallback,.5)
    # Toy RD: 56 frames of six events and ten events this half-day.
    rd = np.full((57,1),6.0)
    rd[-1] = 10
    by_grid = features(np.einsum("sgr,tr->tsg",w,rd))
    by_rd = features(rd)
    for k in by_rd:
        np.testing.assert_allclose(by_grid[k],w@by_rd[k],atol=1e-12)
    u = by_grid["err"][:,0]
    np.testing.assert_allclose(u,[2,2.8,1.6])
    print("Toy cell residuals, mean, SD",u,u.mean(),u.std(ddof=0))
    grid = np.ones((5,5))
    grid[2,2] = 99
    valid = np.ones_like(grid,dtype=bool)
    for radius in (1,2):
        a,mask = ring_mean(grid,valid,radius)
        assert a[2,2] == 1 and mask[2,2] and not mask[0,0]
    with Path(__file__).with_name("feature_dictionary.csv").open(encoding="utf-8-sig") as h:
        rows = list(csv.reader(h))[1:]
    assert Counter(r[0] for r in rows) == dict(X=4,D=28,N=8,J=16,U=4,Q=12,Q_static=3)
    names = {r[1] for r in rows}
    assert len(names) == len(rows)
    for source in "cpar":
        assert all(f"{source}_{k}" in names for k in by_grid)
    assert all(r[8] in names for r in rows if r[0] not in ("Q","Q_static"))
    print("Passed: time windows, zero history, weight conservation, linearity, rings, dictionary.")
