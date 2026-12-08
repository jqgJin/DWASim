"""Sensitivity of the full DWASim fit to one additional path-weight candidate."""
import json
import numpy as np
from paired_revision import (OUT, PROTOCOLS, DATA, INNER_SEEDS, STRESS_PATHS, component_views,
                             digest, evaluate_affinity, select_fusion, select_path_mixture,
                             simplex_weights, split_positions, weighted_view)

GRID = simplex_weights(3, .25)
UNIFORM = (1/3,) * 3
assert len(GRID) == 15 and UNIFORM not in GRID

def run(dataset):
    source = DATA / "data/processed" / dataset / "labels.npz"
    with np.load(source) as f:
        ids, labels = f["train_ids"], f["train_labels"]
    previous = json.loads((OUT / f"paired_{dataset}.json").read_text())
    assert digest(source) == previous["hashes"][source.name]
    values = []
    for path in STRESS_PATHS[dataset]:
        name, = [n for n in previous["hashes"] if n.startswith(f"support_retrieval_components_{dataset}_{path}_")]
        p = DATA / "cache" / name
        assert digest(p) == previous["hashes"][name]
        with np.load(p) as f:
            values.append({k:f[k] for k in ("train_bray","train_jaccard","train_cosine")})

    rows, predictions = [], {}
    seeds = range(20260910,20260915)
    with np.load(OUT / f"paired_{dataset}_queries.npz") as historical:
        for seed,(r,q) in zip(seeds,split_positions(labels,seeds,.2)):
            assert np.array_equal(ids[q],historical[f"id_{seed}"])
            assert np.array_equal(ids[r],historical[f"ref_{seed}"])
            inner = split_positions(labels[r],INNER_SEEDS,.2)
            def views(rows_,cols):
                return [{k:a[np.ix_(rows_,cols)] for k,a in v.items()} for v in values]
            a = views(r,r)
            theta = [select_path_mixture(c,ids[r],labels[r],inner,GRID,10)["selected"]["weights_support_magnitude_direction"] for c in a]
            train = [weighted_view(component_views(c),w) for c,w in zip(a,theta)]
            def fit(grid):
                return select_fusion(train,ids[r],labels[r],inner,grid,10)
            old,new = fit(GRID),fit([*GRID,UNIFORM])
            assert old["grid"] == new["grid"][:-1]
            w0,w1 = old["selected"]["weights"],new["selected"]["weights"]
            assert w1 in (w0,list(UNIFORM))
            query = [weighted_view(component_views(c),w) for c,w in zip(views(q,r),theta)]
            rec = dict(seed=seed,theta=theta,old_weights=w0,new_weights=w1,inner_candidates=new["grid"])
            predictions[f"id_{seed}"],predictions[f"truth_{seed}"] = ids[q],labels[q]
            for tag,w in (("old",w0),("new",w1),("uniform",UNIFORM)):
                m,pred,nd = evaluate_affinity(weighted_view(query,w),ids[r],labels[r],labels[q],10)
                rec[tag] = [m["macro_f1"],m["ndcg_at_10"]]
                predictions[f"pred_{seed}_{tag}"],predictions[f"ndcg_{seed}_{tag}"] = pred,nd
                if tag!="new":
                    key = f"{seed}_full_" + ("learned" if tag=="old" else "uniform")
                    assert np.array_equal(pred,historical["pred_"+key]) and np.array_equal(nd,historical["ndcg_"+key])
            rec["changed"] = int(np.count_nonzero(predictions[f"pred_{seed}_old"]!=predictions[f"pred_{seed}_new"]))
            rows.append(rec)
            print(dataset,seed,w0,"->",w1,rec["changed"],flush=True)
    summary = {k:np.mean([r[k] for r in rows],axis=0).tolist() for k in ("old","new","uniform")}
    summary["uniform_selections"] = sum(r["new_weights"]==list(UNIFORM) for r in rows)
    record = dict(dataset=dataset,paths=STRESS_PATHS[dataset],rows=rows,summary=summary,
                  metric_order=["Macro-F1","NDCG@10"],protocol_sha256=digest(PROTOCOLS/"uniform_candidate_protocol.txt"))
    (OUT/f"uniform_candidate_{dataset}.json").write_text(json.dumps(record,indent=2))
    np.savez_compressed(OUT/f"uniform_candidate_{dataset}_queries.npz",**predictions)
    print(dataset,summary,flush=True)

if __name__=="__main__":
    for name in ("ACM","DBLP"): run(name)
