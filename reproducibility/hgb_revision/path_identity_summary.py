"""Verify saved predictions and report all path/dose cells without selecting winners."""
import json
from pathlib import Path
import argparse
import numpy as np

def run(out,prior):
    res={}; mean=lambda values:float(np.mean(values))
    for ds in ('ACM','DBLP'):
        obj=json.loads((out/f'{ds}.json').read_text()); rows=obj['rows']
        with np.load(out/f'{ds}_queries.npz') as new, np.load(prior/f'paired_{ds}_queries.npz') as old:
            for row in rows:
                seed=row['seed']; lev=row['level']; i=obj['paths'].index(row['path']) if lev else -1
                key=f"{seed}_{i}_{lev}_{row['family']}_{row['mode']}"
                y=new[f'truth_{seed}']; pred=new['pred_'+key]; nd=new['ndcg_'+key]
                f1=mean([2*np.sum((pred==k)&(y==k))/(np.sum(y==k)+np.sum(pred==k)) for k in np.unique(y)])
                assert abs(f1-row['f1'])<1e-12 and abs(mean(nd)-row['ndcg'])<1e-12
            changes={}
            for a,b in [('full_uniform','full_learned'),('cosine_learned','full_learned')]:
                counts=[]
                for seed in range(20260910,20260915):
                    assert np.array_equal(new[f'ids_{seed}'],old[f'id_{seed}'])
                    counts.append(int(np.count_nonzero(old[f'pred_{seed}_{a}']!=old[f'pred_{seed}_{b}'])))
                changes[a+' -> '+b]=counts
        summary={}; by_path={}
        for fam in ('cosine','full'):
            summary[fam]={}; by_path[fam]={}
            for lev in (0,.5,1):
                v={}
                for mode in ('learned','uniform'):
                    sub=[r for r in rows if (r['level'],r['family'],r['mode'])==(lev,fam,mode)]
                    assert len(sub)==(15 if lev else 5)
                    v[mode]={metric:mean([r[metric] for r in sub]) for metric in ('f1','ndcg')}
                    v[mode]['target_weight']=mean([r['affected_weight'] for r in sub]) if lev else 1/3
                v['gap']={m:v['learned'][m]-v['uniform'][m] for m in ('f1','ndcg')}
                summary[fam][str(lev)]=v
            for path in obj['paths']:
                by_path[fam][path]={}
                for lev in (.5,1):
                    g={}
                    for mode in ('learned','uniform'):
                        sel=[r for r in rows if (r['level'],r['path'],r['family'],r['mode'])==(lev,path,fam,mode)]
                        assert len(sel)==5
                        g[mode]={m:mean([r[m] for r in sel]) for m in ('f1','ndcg','affected_weight')}
                    by_path[fam][path][str(lev)]=g
            summary[fam]['primary']=summary[fam]['1']['gap']['f1']-summary[fam]['0']['gap']['f1']
        res[ds]=dict(summary=summary,path_specific=by_path,original_15_point_grid_changed_predictions=changes)
    (out/'summary.json').write_text(json.dumps(res,indent=2),encoding='utf-8')
    for ds,v in res.items():
        for fam,s in v['summary'].items():
            print(ds,fam,'primary',round(s['primary'],5),'absolute/weight at full disruption',s['1'],flush=True)

if __name__=='__main__':
    import os
    hgb = Path(__file__).resolve().parents[1] / 'hgb'
    root = Path(os.environ.get('DWASIM_WORKDIR', hgb)).resolve() / 'revision_runs'
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,default=root/'path_identity')
    p.add_argument('--prior',type=Path,default=root); a=p.parse_args();run(a.out,a.prior)
