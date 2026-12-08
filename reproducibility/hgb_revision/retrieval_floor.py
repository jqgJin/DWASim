"""Path-rule sensitivity with a family-matched empirical retrieval floor."""
import json
import numpy as np
from sklearn.metrics import f1_score
from uniform_candidate import (OUT, PROTOCOLS, DATA, GRID, UNIFORM, INNER_SEEDS, STRESS_PATHS,
                               component_views, digest, evaluate_affinity, select_fusion,
                               select_path_mixture, split_positions, weighted_view)

F, N = "macro_f1_mean", "ndcg_at_10_mean"

def rules(fit):
    grid = fit["grid"]
    u = grid[-1]
    assert u["weights"] == list(UNIFORM)
    def proximity(row):
        return -sum((w-1/3)**2 for w in row["weights"])
    feasible = [row for row in grid if row[N] >= u[N]]
    chosen = max(feasible,key=lambda row:(row[F],row[N],proximity(row)))
    assert chosen[F]>=u[F] and chosen[N]>=u[N]
    return dict(uniform=u,classification=fit["selected"],
                retrieval=max(grid,key=lambda row:(row[N],proximity(row))),floor=chosen)

def run(ds):
    previous = json.loads((OUT/f"paired_{ds}.json").read_text())
    hashes = previous["hashes"]
    src = DATA/"data/processed"/ds/"labels.npz"
    assert digest(src)==hashes[src.name]
    with np.load(src) as f:
        ids,y=f["train_ids"],f["train_labels"]
    data = []
    for path in STRESS_PATHS[ds]:
        name, = [n for n in hashes if n.startswith(f"support_retrieval_components_{ds}_{path}_")]
        p = DATA/"cache"/name
        assert digest(p)==hashes[name]
        with np.load(p) as f:
            data.append({k:f[k] for k in ("train_bray","train_jaccard","train_cosine")})
    records, arrays = [], {}
    seeds=range(20260910,20260915)
    with np.load(OUT/f"paired_{ds}_queries.npz") as old, np.load(OUT/f"uniform_candidate_{ds}_queries.npz") as expanded:
        for seed,(r,q) in zip(seeds,split_positions(y,seeds,.2)):
            assert np.array_equal(ids[r],old[f"ref_{seed}"]) and np.array_equal(ids[q],old[f"id_{seed}"])
            assert not np.intersect1d(ids[r],ids[q]).size
            arrays[f"ref_{seed}"],arrays[f"id_{seed}"],arrays[f"truth_{seed}"]=ids[r],ids[q],y[q]
            inner=split_positions(y[r],INNER_SEEDS,.2)
            for fam in ("full","cosine"):
                blocks=[{k:v[np.ix_(r,r)] for k,v in c.items()} for c in data]
                theta=[select_path_mixture(b,ids[r],y[r],inner,GRID,10)["selected"]["weights_support_magnitude_direction"] for b in blocks] if fam=="full" else [[0,0,1]]*3
                train=[weighted_view(component_views(b),w) for b,w in zip(blocks,theta)]
                fit=select_fusion(train,ids[r],y[r],inner,[*GRID,UNIFORM],10)
                chosen=rules(fit)
                query=[weighted_view(component_views({k:v[np.ix_(q,r)] for k,v in c.items()}),w) for c,w in zip(data,theta)]
                record=dict(seed=seed,family=fam,theta=theta,candidates=fit["grid"],methods={})
                for mode,row in chosen.items():
                    affinity=weighted_view(query,row["weights"])
                    m,pred,nd=evaluate_affinity(affinity,ids[r],y[r],y[q],10)
                    # Independent ranking check with explicit per-query score/ID tie ordering.
                    rank=np.array([np.lexsort((ids[r],-scores))[:10] for scores in affinity])
                    labels=y[r][rank]
                    discount=1/np.log2(2+np.arange(10))
                    check=((labels==y[q,None])*discount).sum(1)/np.array([discount[:min(10,np.sum(y[r]==v))].sum() for v in y[q]])
                    voted=np.array([max(a,key=lambda v:np.sum(a==v)) for a in labels])
                    assert np.array_equal(pred,voted) and np.allclose(nd,check,rtol=0,atol=1e-14)
                    assert abs(f1_score(y[q],voted,average="macro")-m["macro_f1"])<1e-14
                    if mode=="uniform":
                        for k,v in (("pred",pred),("ndcg",nd)): assert np.array_equal(v,old[f"{k}_{seed}_{fam}_uniform"])
                    if mode=="classification" and fam=="full":
                        for k,v in (("pred",pred),("ndcg",nd)): assert np.array_equal(v,expanded[f"{k}_{seed}_new"])
                    key=f"{seed}_{fam}_{mode}"
                    arrays["pred_"+key],arrays["ndcg_"+key]=pred,nd
                    record["methods"][mode]=dict(w=row["weights"],f1=m["macro_f1"],ndcg=m["ndcg_at_10"])
                records.append(record)
            print(ds,seed,flush=True)
    summary={}
    for fam in ("full","cosine"):
        rr=[v["methods"] for v in records if v["family"]==fam]
        summary[fam]={mode:[np.mean([v[mode][m] for v in rr]) for m in ("f1","ndcg")] for mode in rr[0]}
    obj=dict(summary=summary,folds=records,paths=STRESS_PATHS[ds],metric_order=["Macro-F1","NDCG@10"],
             protocol_hash=digest(PROTOCOLS/"retrieval_floor_protocol.txt"),source_hashes=hashes)
    (OUT/f"retrieval_floor_{ds}.json").write_text(json.dumps(obj,indent=2))
    np.savez_compressed(OUT/f"retrieval_floor_{ds}_queries.npz",**arrays)
    print(ds,json.dumps(summary),flush=True)

if __name__=="__main__":
    for ds in ("ACM","DBLP"): run(ds)
