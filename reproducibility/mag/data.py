"""OGB raw CSV, HeCo AMiner, or a deterministic tiny graph for software checks."""
import csv
import gzip
import hashlib
from pathlib import Path
import numpy as np
from scipy import sparse

def digest(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(2**20), b''): h.update(chunk)
    return h.hexdigest()

def incidence(edges, shape):
    a = sparse.csr_matrix((np.ones(len(edges), np.float32), (edges[:,0], edges[:,1])), shape=shape)
    a.data.fill(1)
    a.sort_indices()
    return a

def load(name, root):
    root = Path(root)
    if name == 'toy':
        g = np.random.default_rng(123)
        y = np.repeat(np.arange(4), 24)
        ids = np.arange(len(y)).reshape(4, 24)
        def graph():
            return incidence(np.c_[np.repeat(ids.ravel(), 3), g.integers(0, 40, size=3*len(y))], (len(y),40))
        return y, [ids[:,:12].ravel(),ids[:,12:18].ravel(),ids[:,18:].ravel()], [graph(),graph()], {}
    if name == 'aminer':
        files = [root/f for f in ('labels.npy','train_60.npy','val_60.npy','test_60.npy','pa.txt','pr.txt')]
        y,t,v,q=[np.load(f,allow_pickle=False) for f in files[:4]]
        graphs=[incidence(np.loadtxt(f,dtype=np.int32),(len(y),c)) for f,c in zip(files[4:],(13329,35890))]
        return y,[t,v,q],graphs,{str(f.name):digest(f) for f in files}
    raw=root/'raw'
    count=raw/'num-node-dict.csv.gz'
    with gzip.open(count,'rt') as f: sizes=next(csv.DictReader(f))
    n=int(sizes['paper']); na=int(sizes['author'])
    def numeric(p): return np.loadtxt(p,delimiter=',',dtype=np.int32)
    lab=raw/'node-label/paper/node-label.csv.gz'
    splits=[root/'split/time/paper'/f'{k}.csv.gz' for k in ('train','valid','test')]
    edgefiles=[raw/'relations'/rel/'edge.csv.gz' for rel in ('author___writes___paper','paper___cites___paper')]
    y=numeric(lab).reshape(-1)
    if n!=len(y): raise ValueError('OGB paper count/labels mismatch')
    graphs=[incidence(numeric(edgefiles[0])[:,::-1],(n,na)),incidence(numeric(edgefiles[1]),(n,n))]
    return y,[numeric(f).reshape(-1) for f in splits],graphs,{str(f.relative_to(root)):digest(f) for f in [count,lab,*splits,*edgefiles]}

def indicator(a,level):
    b=a.copy(); b.data=(b.data>=level).astype(np.float32); b.eliminate_zeros(); return b

class Reference:
    """Reuse reference norms and frequent thresholds across query blocks."""
    def __init__(self,r):
        self.r=r.tocsr();d=r.astype(np.float64)
        self.transpose=d.T.tocsr();self.mass=np.asarray(d.sum(1)).T
        self.squared=np.asarray(d.multiply(d).sum(1)).T;self.nnz=r.getnnz(1)[None,:]
        self.levels=np.unique(r.data);self.cap=int(r.data.max(initial=0))
        self.frequent={}
    def threshold(self,level):
        if level in self.frequent:return self.frequent[level]
        t=indicator(self.r,level).T.tocsr()
        if level<=4:self.frequent[level]=t
        return t

def kernel_block(q,r):
    """Exact nonnegative integer profiles: sum min(x,y) via level-set intersections."""
    q=q.tocsr()
    if not isinstance(r,Reference):r=Reference(r)
    support=(indicator(q,1)@r.threshold(1)).toarray()
    union=q.getnnz(1)[:,None]+r.nnz-support
    def ratio(a,b,empty):
        return np.divide(a,b,out=np.full(a.shape,empty,dtype=np.float64),where=b!=0)
    s=ratio(support,union,1.)
    # Changes to indicator sets occur only AFTER an observed integer count.
    cap=int(min(q.data.max(initial=0),r.cap))
    levels=np.union1d(q.data,r.levels).astype(np.int64)
    levels=levels[(levels>=1)&(levels<cap)]
    lo=1; inter=np.zeros(support.shape,np.float64)
    if cap:
        for hi in [*levels,cap]:
            hits=support if lo==1 else (indicator(q,lo)@r.threshold(lo)).toarray()
            inter+=(hi-lo+1)*hits;lo=hi+1
    q64=q.astype(np.float64)
    mass=np.asarray(q64.sum(1))+r.mass
    den=np.sqrt(np.asarray(q64.multiply(q64).sum(1))*r.squared)
    c=ratio((q64@r.transpose).toarray(),den,0.);c[mass==0]=1.
    return np.stack([s,ratio(2*inter,mass,1.),c],axis=-1).astype(np.float32)

def sketch_map(n,dim,rng):
    return sparse.csr_matrix((rng.choice(np.array([-1,1],np.float32),n),(np.arange(n),rng.integers(dim,size=n))),shape=(n,dim))
