"""Single-head, fixed-neighborhood HAN comparator. No DGL dependency."""
import json
from pathlib import Path
import numpy as np
import scipy.sparse as sp
import torch
from torch import nn
from torch.nn import functional as F
from sklearn.preprocessing import normalize
from sklearn.metrics import f1_score
from paired_revision import OUT, PROTOCOLS, DATA, digest, STRESS_PATHS, split_positions, evaluate_affinity

def inputs(ds):
    rng = np.random.default_rng(4732924)
    xx, graphs, hashes = [], [], {}
    for path in STRESS_PATHS[ds]:
        p, = (DATA/"cache").glob(f"full_profile_{ds}_{path}_*.npz")
        a = sp.load_npz(p).tocsr()
        a.eliminate_zeros()
        hashes[p.name] = digest(p)
        x = a.astype(np.float32) @ rng.standard_normal((a.shape[1],16)).astype(np.float32)
        xx.append(normalize(x))
        pairs = np.zeros((a.shape[0],16),np.int64)
        mask = np.zeros_like(pairs,dtype=bool)
        for i in range(a.shape[0]):
            nbr = a.indices[a.indptr[i]:a.indptr[i+1]]
            if len(nbr)>16: nbr = rng.choice(nbr,16,replace=False)
            pairs[i,:len(nbr)], mask[i,:len(nbr)] = nbr, True
        graphs.append((torch.from_numpy(pairs),torch.from_numpy(mask)))
    return torch.from_numpy(np.concatenate(xx,axis=1)),graphs,hashes

class Attention(nn.Module):
    def __init__(self,n_paths,n_classes):
        super().__init__()
        self.enc = nn.ModuleList([nn.Linear(16*n_paths,16,bias=False) for _ in range(n_paths)])
        self.src = nn.Parameter(torch.empty(n_paths,16))
        self.dst = nn.Parameter(torch.empty(n_paths,16))
        for a in (self.src,self.dst): nn.init.xavier_uniform_(a)
        self.semantic = nn.Sequential(nn.Linear(16,32),nn.Tanh(),nn.Linear(32,1,bias=False))
        self.out = nn.Linear(16,n_classes)

    def forward(self,x,graphs):
        x = F.dropout(x,.2,self.training)
        zz = []
        for i,(ind,mask) in enumerate(graphs):
            v = self.enc[i](x)
            logits = F.leaky_relu((v@self.src[i])[ind]+(v@self.dst[i])[:,None],.2)
            w = logits.masked_fill(~mask,-1e9).softmax(1)*mask
            zz.append(F.elu((w[:,:,None]*v[ind]).sum(1)))
        z = torch.stack(zz,1)
        beta = self.semantic(z).mean(0).softmax(0)
        h = (z*beta).sum(1)
        return self.out(h), h

def run(ds):
    torch.set_num_threads(2)
    out = OUT
    out.mkdir(parents=True, exist_ok=True)
    x,g,hashes = inputs(ds)
    with np.load(DATA/"data/processed"/ds/"labels.npz") as f:
        ids,y = f["train_ids"],f["train_labels"]
    labels = torch.as_tensor(y.astype(np.int64))
    rows, arrays = [],{}
    for seed,(r,q) in zip(range(20260910,20260915),split_positions(y,range(20260910,20260915),.2)):
        torch.manual_seed(seed)
        model = Attention(len(g),int(y[r].max())+1)
        opt = torch.optim.Adam(model.parameters(),lr=.01,weight_decay=.0005)
        for _ in range(50):
            opt.zero_grad()
            loss = F.cross_entropy(model(x,g)[0][ids[r]],labels[r])
            loss.backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            logits,h = model(x,g)
            pred = logits[ids[q]].argmax(1).numpy()
            h = F.normalize(h,dim=1)
            aff = (h[ids[q]]@h[ids[r]].T).numpy()
        metrics,_,nd = evaluate_affinity(aff,ids[r],y[r],y[q],10)
        rows.append(dict(seed=seed,macro_f1=float(f1_score(y[q],pred,average="macro")),ndcg_at_10=metrics["ndcg_at_10"]))
        for k,val in (("pred",pred),("ndcg",nd),("id",ids[q]),("ref",ids[r]),("truth",y[q])):
            arrays[f"{k}_{seed}"]=val
        print(ds,seed,"attention complete",flush=True)
    np.savez_compressed(out/f"attention_{ds}_queries.npz",**arrays)
    (out/f"attention_{ds}.json").write_text(json.dumps(dict(rows=rows,hashes=hashes,protocol=digest(PROTOCOLS/"attention_protocol.txt")),indent=2))

if __name__=="__main__":
    for ds in ("ACM","DBLP"): run(ds)
