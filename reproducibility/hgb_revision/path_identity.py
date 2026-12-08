"""Path-identity intervention on frozen complete-profile affinities (training pool only)."""
import argparse, hashlib, json, platform, sys
from pathlib import Path
import numpy as np
import sklearn

def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def run(a):
    sys.path.insert(0,str(a.baseline))
    from dwasim.data import STRESS_PATHS
    from dwasim.selection import split_positions, simplex_weights, select_path_mixture, select_fusion, INNER_SEEDS
    from dwasim.fusion import weighted_view, component_views
    from dwasim.evaluation import evaluate_affinity
    from sklearn.metrics import f1_score
    ds=a.dataset; out=a.out;out.mkdir(exist_ok=True,parents=True)
    paths=STRESS_PATHS[ds]; grid=simplex_weights(3,.25); u=[1/3]*3
    info=json.loads((a.prior/f'paired_{ds}.json').read_text())
    lab=a.data/'data/processed'/ds/'labels.npz'
    hashes={lab.name:sha(lab)}; assert hashes[lab.name]==info['hashes'][lab.name]
    with np.load(lab) as f: ids,y=f['train_ids'],f['train_labels']
    table=[]
    for path in paths:
        nm,=[n for n in info['hashes'] if n.startswith(f'support_retrieval_components_{ds}_{path}_')]
        f=a.data/'cache'/nm;hashes[nm]=sha(f);assert hashes[nm]==info['hashes'][nm]
        with np.load(f) as v: table.append({k:v[k] for k in ('train_jaccard','train_bray','train_cosine')})
    rows=[]; arrays={}; seeds=list(range(20260910,20260915))
    past_file=a.prior/f'retrieval_floor_{ds}_queries.npz'; hashes[past_file.name]=sha(past_file)
    with np.load(past_file) as past:
        for seed,(r,q) in zip(seeds,split_positions(y,seeds,.2)):
            assert np.array_equal(ids[q],past[f'id_{seed}'])
            inner=split_positions(y[r],INNER_SEEDS,.2); order=np.random.default_rng(seed+900).permutation(len(ids))
            arrays.update({f'ids_{seed}':ids[q],f'refs_{seed}':ids[r],f'truth_{seed}':y[q],f'order_{seed}':ids[order]})
            def fitpath(i,perm):
                cols=perm[r]; query=perm[q]
                tr={k:v[np.ix_(cols,cols)] for k,v in table[i].items()}
                te={k:v[np.ix_(query,cols)] for k,v in table[i].items()}
                theta=select_path_mixture(tr,ids[r],y[r],inner,grid,10)['selected']['weights_support_magnitude_direction']
                return {fam:(weighted_view(component_views(tr),w),weighted_view(component_views(te),w),w)
                        for fam,w in [('full',theta),('cosine',[0,0,1])]}
            identity=np.arange(len(ids)); clean=[fitpath(i,identity) for i in range(3)]
            for frac in (0,.5,1):
                perm=identity.copy(); ix=order[:int(frac*len(ids))];perm[ix]=np.roll(ix,1)
                assert len(np.unique(perm))==len(ids) and np.count_nonzero(perm!=identity)==len(ix)
                for i in (range(3) if frac else [-1]):
                    views=clean.copy()
                    if frac: views[i]=fitpath(i,perm)
                    for fam in ('cosine','full'):
                        tr,te,theta=zip(*(v[fam] for v in views))
                        fitted=select_fusion(tr,ids[r],y[r],inner,grid+[u],10)['selected']['weights']
                        for mode,w in [('uniform',u),('learned',fitted)]:
                            aff=weighted_view(te,w)
                            m,pred,nd=evaluate_affinity(aff,ids[r],y[r],y[q],10)
                            labs=y[r][np.array([np.lexsort((ids[r],-v))[:10] for v in aff])]
                            check=np.array([max(v,key=lambda k:np.count_nonzero(v==k)) for v in labs])
                            discount=1/np.log2(2+np.arange(10))
                            assert np.array_equal(check,pred) and abs(f1_score(y[q],check,average='macro')-m['macro_f1'])<1e-12
                            assert np.allclose(nd,(discount*(labs==y[q,None])).sum(1)/np.array([discount[:min(10,np.sum(y[r]==k))].sum() for k in y[q]]),rtol=0,atol=1e-14)
                            if not frac:
                                key=f'{seed}_{fam}_'+('classification' if mode=='learned' else 'uniform')
                                assert np.array_equal(pred,past['pred_'+key]) and np.array_equal(nd,past['ndcg_'+key])
                            key=f'{seed}_{i}_{frac}_{fam}_{mode}'
                            arrays['pred_'+key]=pred;arrays['ndcg_'+key]=nd
                            rows.append(dict(seed=seed,path=paths[i] if i>=0 else None,level=frac,family=fam,mode=mode,w=w,theta=theta,f1=m['macro_f1'],ndcg=m['ndcg_at_10'],affected_weight=w[i] if i>=0 else None))
            print(ds,seed,'complete',flush=True)
    assert len(rows)==140
    np.savez_compressed(out/f'{ds}_queries.npz',**arrays)
    obj=dict(dataset=ds,paths=paths,rows=rows,hashes=hashes,protocol=sha(Path(__file__).with_name('PROTOCOL.md')),implementation=sha(Path(__file__)),python=platform.python_version(),numpy=np.__version__,sklearn=sklearn.__version__)
    (out/f'{ds}.json').write_text(json.dumps(obj,indent=2),encoding='utf-8')

if __name__=='__main__':
    from paired_revision import DATA, HGB, OUT
    p=argparse.ArgumentParser()
    p.add_argument('dataset',choices=['ACM','DBLP'])
    for name,d in [('data',DATA),('baseline',HGB),('prior',OUT),('out',OUT/'path_identity')]:
        p.add_argument('--'+name,type=Path,default=d)
    run(p.parse_args())
