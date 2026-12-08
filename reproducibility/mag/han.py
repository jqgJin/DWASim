"""Supervised, sampled HAN-style control using structure only (not an official checkpoint)."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from sklearn.metrics import f1_score
from weights import save_weights, load_weights

FANOUT = 16  # plus a self-loop

def neighborhoods(rows, ids, path, seed):
    out = np.full((len(ids), FANOUT+1), -1, np.int32)
    rows.sort_indices()
    for i,node in enumerate(ids):
        neighbors = rows.indices[rows.indptr[i]:rows.indptr[i+1]]
        neighbors = neighbors[neighbors != node]
        if len(neighbors)>FANOUT:
            rng = np.random.default_rng([seed, path, int(node)])
            neighbors = rng.choice(neighbors, FANOUT, replace=False)
        out[i,0] = node
        out[i,1:1+len(neighbors)] = neighbors
    return out

class HAN(nn.Module):
    def __init__(self, dim, classes):
        super().__init__()
        self.proj=nn.ModuleList([nn.Linear(dim,32,bias=False) for _ in range(2)])
        self.att=nn.Parameter(torch.empty(2,2,4,8))
        nn.init.xavier_uniform_(self.att)
        self.semantic=nn.Sequential(nn.Linear(32,32), nn.Tanh(), nn.Linear(32,1,bias=False))
        self.head=nn.Linear(32,classes)

    def paths(self, x, valid):
        z=[]
        for p in range(2):
            h=self.proj[p](x[:,p]).reshape(len(x),x.shape[2],4,8)
            a=F.leaky_relu((h[:,:1]*self.att[p,0]).sum(-1)+(h*self.att[p,1]).sum(-1),.2)
            a=a.masked_fill(~valid[:,p,:,None],float('-inf')).softmax(1)
            z.append(F.elu((a[...,None]*h).sum(1).flatten(1)))
        return torch.stack(z,1)

    def combine(self,z,beta):
        h=(z*beta.reshape(1,2,1)).sum(1)
        return self.head(F.dropout(h,.2,training=self.training)),h

def path_batch(model,features,neighbors,idx,device):
    ids=neighbors[idx]
    x=torch.as_tensor(features[np.maximum(ids,0)],device=device)
    mask=torch.as_tensor(ids>=0,device=device)
    return model.paths(x,mask)

@torch.no_grad()
def all_paths(model,features,neighbors,device):
    return torch.cat([path_batch(model,features,neighbors,slice(i,i+128),device)
                      for i in range(0,len(neighbors),128)])

def fit_han(root,run,yi,yv,classes,device,seed,epochs):
    features=np.load(root/'paper_X.npy',mmap_mode='r')
    train=np.load(root/'train_neighbors.npy',mmap_mode='r')
    valid=np.load(root/'valid_neighbors.npy',mmap_mode='r')
    rng=np.random.default_rng(seed);torch.manual_seed(seed)
    model=HAN(features.shape[1],len(classes)).to(device)
    opt=torch.optim.AdamW(model.parameters(),lr=.003)
    targets=torch.as_tensor(yi,dtype=torch.long,device=device); best=-1.; history=[]
    for ep in range(epochs):
        model.train();perm=rng.permutation(len(train))
        for i in range(0,len(perm),128):
            ids=perm[i:i+128];z=path_batch(model,features,train,ids,device)
            beta=model.semantic(z).mean(0).squeeze(-1).softmax(0)
            logits,_=model.combine(z,beta)
            loss=F.cross_entropy(logits,targets[torch.as_tensor(ids,device=device)])
            opt.zero_grad();loss.backward();opt.step()
        model.eval()
        with torch.no_grad():
            z=all_paths(model,features,train,device)
            beta=model.semantic(z).mean(0).squeeze(-1).softmax(0)
            logits,_=model.combine(all_paths(model,features,valid,device),beta)
            val=float(f1_score(yv,classes[logits.argmax(1).cpu().numpy()],labels=np.unique(yv),average='macro',zero_division=0))
        history.append(val)
        if val>best:
            best=val
            save_weights(run/'han.npz',model,beta)
    return history

@torch.no_grad()
def predict_han(root,run,classes):
    features=np.load(root/'paper_X.npy',mmap_mode='r')
    model=HAN(features.shape[1],len(classes));beta=load_weights(run/'han.npz',model);model.eval()
    def encode(split):
        ns=np.load(root/f'{split}_neighbors.npy',mmap_mode='r')
        return model.combine(all_paths(model,features,ns,'cpu'),beta)
    logits,h=encode('test');_,ref=encode('train')
    return classes[logits.argmax(1).numpy()],F.normalize(h),F.normalize(ref)
