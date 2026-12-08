import gzip
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
from scipy.sparse import csr_matrix
from data import kernel_block, load
from han import neighborhoods
from run import prepare,fit,evaluate,SEED

class Checks(unittest.TestCase):
    def test_exact_scores(self):
        rng=np.random.default_rng(9);q=rng.integers(0,13,(15,29));r=rng.integers(0,7,(20,29))
        q[0]=0;r[0]=0;q[q<7]=0;r[r<4]=0
        got=kernel_block(csr_matrix(q),csr_matrix(r))
        for i,x in enumerate(q):
            for j,y in enumerate(r):
                den=np.linalg.norm(x)*np.linalg.norm(y)
                u=np.count_nonzero(x+y)
                expect=[np.count_nonzero((x!=0)&(y!=0))/u if u else 1,
                        2*np.minimum(x,y).sum()/(x.sum()+y.sum()) if u else 1,
                        (x@y)/den if den else int(u==0)]
                np.testing.assert_allclose(got[i,j],expect,atol=1e-6)

    def test_neighbor_reproducibility(self):
        a=csr_matrix(np.ones((3,37)));ids=np.array([5,10,35]);x=neighborhoods(a,ids,0,13)
        self.assertTrue((x[:,0]==ids).all())
        self.assertEqual(len(np.unique(x[1])),17)
        np.testing.assert_array_equal(x[1:],neighborhoods(a[1:],ids[1:],0,13))

    def test_mag_layout_and_training(self):
        # Same directory/CSV schema as ogbn-mag, but strictly a software fixture.
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);y,split,graphs,_=load('toy',root)
            def write(rel,content):
                p=root/rel;p.parent.mkdir(parents=True,exist_ok=True)
                with gzip.open(p,'wt') as f:f.write(content)
            def numeric(rel,arr):
                write(rel,'\n'.join(','.join(map(str,row)) for row in np.asarray(arr).reshape(len(arr),-1)))
            write('raw/num-node-dict.csv.gz','paper,author\n96,40\n')
            numeric('raw/node-label/paper/node-label.csv.gz',y)
            for k,idx in zip(('train','valid','test'),split):numeric(f'split/time/paper/{k}.csv.gz',idx)
            for j,rel in enumerate(('author___writes___paper','paper___cites___paper')):
                edges=np.array(graphs[j].nonzero()).T
                numeric('raw/relations/'+rel+'/edge.csv.gz',edges[:,::-1] if j==0 else edges)
            a=SimpleNamespace(work=root/'run',dataset='mag',root=root,block=7,per_class=6,val_n=12,test_n=17,device='cpu',epochs=3,fit_seed=SEED)
            prepare(a);meta=json.loads((a.work/'prepared.json').read_text())
            self.assertEqual(meta['split_sizes'],dict(train=24,valid=12,test=17))
            # Fit must succeed even if test labels cannot be read.
            label=a.work/'test_y.npy';hidden=a.work/'withheld.npy';label.rename(hidden)
            fit(a);hidden.rename(label)
            locked=json.loads((a.work/'fit/locked.json').read_text());w=np.array(locked['models']['soft_neighbor'])
            self.assertAlmostEqual(float(w.sum()),1.,places=5);self.assertGreater(float(w.max()-w.min()),1e-6)
            evaluate(a)
            report=json.loads((a.work/'evaluation/metrics.json').read_text())
            self.assertTrue(all(0<=v<=1 for row in report['metrics'].values() for v in row.values()))
            self.assertIn('sampled_han',report['metrics'])
            with np.load(a.work/'evaluation/frozen_predictions.npz') as z:
                self.assertEqual(z['sampled_han_rank'].shape,(17,10))
                self.assertEqual(z['soft_neighbor_pred'].shape,(17,))
            # Give the fixture 16 training papers per class so the second budget
            # exercises both nesting and clipping against the available pool.
            grid=np.arange(len(y)).reshape(4,24)
            for k,idx in [('train',grid[:,:16]),('valid',grid[:,16:20]),('test',grid[:,20:])]:
                numeric('split/time/paper/'+k+'.csv.gz',idx.ravel())
            a.work=root/'base12';a.per_class=12
            prepare(a)
            a.extend_from=a.work;a.work=root/'larger';a.per_class=24
            prepare(a)
            for key in ('valid_ids','test_ids','paper_X','valid_X','test_X','test_neighbors'):
                np.testing.assert_array_equal(np.load(a.work/(key+'.npy')),np.load(a.extend_from/(key+'.npy')))
            old=np.load(a.extend_from/'train_ids.npy');new=np.load(a.work/'train_ids.npy')
            assert len(old)==48 and len(new)==64 and np.isin(old,new).all()

if __name__=='__main__':unittest.main()
