"""Matched factorial comparison on the existing labeled training pool only."""
from pathlib import Path
import hashlib
import json
import os
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
HGB = HERE.parent / "hgb"
DATA = Path(os.environ.get("DWASIM_WORKDIR", HGB)).resolve()
OUT = DATA / "revision_runs"
PROTOCOLS = HERE / "protocols"
sys.path.insert(0, str(HGB))
from dwasim.selection import INNER_SEEDS, split_positions, simplex_weights, select_path_mixture, select_fusion
from dwasim.data import STRESS_PATHS
from dwasim.fusion import component_views, weighted_view
from dwasim.evaluation import evaluate_affinity

def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def run(ds):
    out = OUT
    out.mkdir(parents=True, exist_ok=True)
    protocol = PROTOCOLS / "paired_protocol.txt"
    source = DATA / "data/processed" / ds / "labels.npz"
    with np.load(source) as f:
        ids, y = f["train_ids"], f["train_labels"]
    paths = STRESS_PATHS[ds]
    table, hashes = [], {source.name:digest(source), protocol.name:digest(protocol)}
    for path in paths:
        candidates = [p for p in (DATA/"cache").glob(f"support_retrieval_components_{ds}_{path}_*.npz") if "_half_" not in p.name]
        p, = candidates
        with np.load(p) as f:
            table.append({k:f[k] for k in ("train_jaccard","train_bray","train_cosine")})
        hashes[p.name] = digest(p)
    assert all(a.shape==(len(ids),len(ids)) for c in table for a in c.values())
    rows = []
    dense_grid = simplex_weights(3,.25)
    arrays = {}
    for seed,(r,q) in zip(range(20260910,20260915),split_positions(y,range(20260910,20260915),.2)):
        splits = split_positions(y[r], INNER_SEEDS,.2)
        a = [{k:v[np.ix_(r,r)] for k,v in c.items()} for c in table]
        b = [{k:v[np.ix_(q,r)] for k,v in c.items()} for c in table]
        arrays[f"id_{seed}"], arrays[f"ref_{seed}"], arrays[f"truth_{seed}"] = ids[q], ids[r], y[q]
        for family, grid in (("cosine",[(0,0,1)]),("magnitude",[(0,1,0)]),("vertex",np.eye(3).tolist()),("full",dense_grid)):
            theta = [grid[0] if len(grid)==1 else select_path_mixture(c,ids[r],y[r],splits,grid,10)["selected"]["weights_support_magnitude_direction"] for c in a]
            train = [weighted_view(component_views(c),w) for c,w in zip(a,theta)]
            query = [weighted_view(component_views(c),w) for c,w in zip(b,theta)]
            learned = select_fusion(train,ids[r],y[r],splits,dense_grid,10)["selected"]["weights"]
            for mode,w in (("uniform",[1/3]*3),("learned",learned)):
                metrics,pred,ndcg = evaluate_affinity(weighted_view(query,w),ids[r],y[r],y[q],10)
                key = f"{seed}_{family}_{mode}"
                arrays["pred_"+key],arrays["ndcg_"+key] = pred,ndcg
                rows.append(dict(seed=seed,family=family,mode=mode,theta=theta,w=w,**metrics))
        print(ds,seed,"complete",flush=True)
    np.savez_compressed(out/f"paired_{ds}_queries.npz",**arrays)
    result = dict(paths=paths,inner_seeds=list(INNER_SEEDS),hashes=hashes,rows=rows)
    (out/f"paired_{ds}.json").write_text(json.dumps(result,indent=2),encoding="utf-8")

if __name__ == "__main__":
    for name in ("ACM","DBLP"):
        run(name)
