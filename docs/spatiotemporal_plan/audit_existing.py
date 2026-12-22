"""Read-only diagnostics for the 500 m / 12 h research plan. No training or writes."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

P = Path(__file__).resolve().parents[2] / "data" / "processed"
G = pd.read_parquet(P / "native/grid_reference.parquet").sort_values("grid_id")
W = pd.read_parquet(P / "grid_rd_allocation.parquet")
S = pd.read_parquet(P / "sequence_index_lb28_t2_purge30.parquet")
print("old split sizes", S.groupby("split").size().to_dict())
train_end = S.loc[S.split.eq("train"), "input_end_exclusive"].max()
print("latest training input cutoff", train_end)
T = pd.date_range(S.input_start.min(), S.target_interval_end.max(), freq="12h", inclusive="left")
n_train = int((T < train_end).sum())
k = G.grid_id.map(W.groupby("grid_id").size()).fillna(0).to_numpy()
print("grid cells, frames, districts, links",len(G),len(T),W.reporting_district.nunique(),len(W))
print("no / single / multiple RD", (k == 0).sum(), (k == 1).sum(), (k > 1).sum())
print("no RD effective area share",G.loc[k == 0,"analysis_weight"].sum()/G.analysis_weight.sum())
print("max abs weight sum error", (W.groupby("reporting_district").allocation_weight.sum() - 1).abs().max())

# Reproduce 2_build_dataset's longitude/latitude bounding-box approximation
# on known interior points (centres of kept grid polygons).
geo = json.loads((P / "analysis_grid.geojson").read_text(encoding="utf-8"))
cells = {f["properties"]["grid_id"]: f["geometry"]["coordinates"][0] for f in geo["features"]}
corners = np.asarray([cells[i][:4] for i in G.grid_id])
lo,hi = corners.min(axis=1),corners.max(axis=1)
centers = corners.mean(axis=1)
dw,dh = np.median(hi-lo,axis=0)
x0 = np.median(lo[:,0]-G.col.to_numpy()*dw)
y1 = np.median(hi[:,1]+G.row.to_numpy()*dh)
cc = np.floor((centers[:,0]-x0)/dw).astype(int)
rr = np.floor((y1-centers[:,1])/dh).astype(int)
ok = (cc == G.col.to_numpy()) & (rr == G.row.to_numpy())
print("centre mismatch", (~ok).sum(), "of",len(G), "max row/col drift",
      np.abs(rr-G.row.to_numpy()).max(),np.abs(cc-G.col.to_numpy()).max())

# Verify actual points against the four edges of the assigned convex cell.
# Use 2021 rows only. This is independent of any downstream predictions.
cols = ["DR_NO", "DATE OCC", "Crm Cd", "LAT", "LON"]
events = pd.read_csv(P.parent / "crime/2nrs-mtv8.csv", usecols=cols, dtype="string")
codes = pd.read_csv(P.parent / "taxonomies/crime_taxonomy_v1.csv", dtype="string")
valid = events["DATE OCC"].str.slice(6,10).eq("2021") & events["Crm Cd"].isin(codes.crime_cd)
events = events.loc[valid & events.DR_NO.notna()].drop_duplicates("DR_NO")
xy = events[["LON","LAT"]].apply(pd.to_numeric,errors="coerce").dropna().to_numpy(dtype=float)
j = np.floor((xy[:,0]-x0)/dw).astype(int)
i = np.floor((y1-xy[:,1])/dh).astype(int)
width = int(G.col.max())+1
ix = pd.Index(G.grid_id).get_indexer(i*width+j)
mapped = (ix>=0) & (j>=0) & (j<width) & (i>=0) & (i<=G.row.max())
p = corners[ix[mapped]]
edges = np.roll(p,-1,axis=1)-p
v = xy[mapped,None,:]-p
cross = edges[:,:,0]*v[:,:,1]-edges[:,:,1]*v[:,:,0]
inside = (cross >= -1e-12).all(axis=1) | (cross <= 1e-12).all(axis=1)
print("2021 coded unique points assigned, outside assigned polygon, share",len(p),(~inside).sum(),(~inside).mean())

pf = pq.ParquetFile(P / "native/fast_grid_frame.parquet")
print("rows",pf.metadata.num_rows)
assert pf.metadata.num_rows == len(T)*len(G)
for name in ("crime_count_total","cfs_total","arrest_total","stop_count"):
    x = np.full((len(T),len(G)),np.nan,dtype=np.float32)
    for batch in pf.iter_batches(batch_size=200000,columns=["grid_id","frame_start",name]):
        b = batch.to_pandas()
        i = T.get_indexer(b.frame_start)
        j = pd.Index(G.grid_id).get_indexer(b.grid_id)
        assert min(i.min(), j.min()) >= 0
        x[i,j] = b[name].to_numpy()
    assert np.isfinite(x).all()
    print(name, "nonzero share",round(float((x>0).mean()),7), "sum outside RD",float(x[:,k==0].sum(dtype=np.float64)))
    # All valid 28 day histories, training inputs only. Same half-day over 7 days.
    pos = eq = eq_pos = total = 0
    for t in range(56,n_train):
        cur = x[t] > 0
        same = (x[t-14:t:2] == x[t-2]).all(axis=0)
        total += len(cur)
        pos += cur.sum()
        eq += same.sum()
        eq_pos += (same & cur).sum()
    print("zero variance fraction: all / conditioned on current positive",round(eq/total,5),round(eq_pos/pos,5))
    del x

# Preserve calendar cut points in every experiment, trim left of training
# and right of train and validation, keeping the same test origins.
for split,b in S.groupby("split",sort=False):
    use = b.iloc[56 if split=="train" else 0 : -56 if split!="test" else None]
    print("proposed",split,len(use),use.input_start.min()-pd.Timedelta(days=28),
          use.target_interval_start.min(),use.target_interval_end.max())
