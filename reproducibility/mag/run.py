"""Three explicit stages: prepare structure, fit using train/validation, locked test evaluation."""
import argparse, itertools, json, platform, shutil, time
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from sklearn.metrics import f1_score
from data import load, digest, kernel_block, sketch_map, Reference
from han import FANOUT, neighborhoods, fit_han, predict_han
from weights import save_weights, load_weights

SEED=4732924
DIM=32
def savej(p,obj): p.write_text(json.dumps(obj,indent=2),encoding='utf8')
def readj(p): return json.loads(p.read_text(encoding='utf8'))
def extend_references(old,train,y,cap):
    """Add only training-period papers. A separate RNG leaves the sketch unchanged."""
    if len(old)!=len(np.unique(old)) or not np.isin(old,train).all():
        raise ValueError('Invalid parent reference IDs')
    rng=np.random.default_rng(SEED+24)
    extras=[old]
    labels=y[train]
    for c in np.unique(labels):
        pool=train[labels==c]
        used=old[y[old]==c]
        target=min(cap,len(pool))
        if len(used)>target:raise ValueError('Budget cannot shrink the parent pool')
        extras.append(rng.choice(np.setdiff1d(pool,used),target-len(used),replace=False))
    return np.sort(np.concatenate(extras))
def resources():
    try:
        import resource,sys
        rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        rss=int(rss if sys.platform=='darwin' else rss*1024)
    except ImportError:
        rss=None
    return dict(peak_process_rss_bytes=rss,peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated() if torch.cuda.is_initialized() else None)
def prepare(a):
    start=time.perf_counter()
    out=a.work; out.mkdir(parents=True,exist_ok=False)
    y,parts,graphs,source=load(a.dataset,a.root)
    rng=np.random.default_rng(SEED)
    concatenated=np.concatenate(parts)
    if concatenated.min()<0 or concatenated.max()>=len(y) or len(concatenated)!=len(np.unique(concatenated)): raise ValueError('Invalid split IDs')
    tr,va,te=parts
    parent=getattr(a,'extend_from',None)
    if parent is not None:
        prior=readj(parent/'prepared.json')
        if (a.dataset!='mag' or prior['dataset']!='mag' or prior['seed']!=SEED or prior['source_hashes']!=source
            or prior['settings']['per_class']!=12 or a.per_class!=24 or prior['settings']['val_n']!=a.val_n
            or prior['settings']['test_n']!=a.test_n):
            raise ValueError('Expected matching MAG source and 12-to-24 protocol')
    if a.dataset=='mag':
        # Caps apply to training labels only; validation/test IDs sampled without labels.
        train_labels=y[tr]
        sampled=[]
        for c in np.unique(train_labels):
            pool=tr[train_labels==c]
            cap=12 if parent is not None else a.per_class
            sampled.append(rng.choice(pool,min(cap,len(pool)),replace=False))
        tr=np.concatenate(sampled)
        va=rng.choice(va,min(len(va),a.val_n),replace=False)
        if a.test_n is not None:te=rng.choice(te,min(len(te),a.test_n),replace=False)
    ids={k:np.sort(v) for k,v in zip(('train','valid','test'),(tr,va,te))}
    if parent is not None:
        for k,v in ids.items():
            path=parent/f'{k}_ids.npy'
            if digest(path)!=prior['ids_hash'][k] or not np.array_equal(v,np.load(path)):
                raise ValueError('Parent split mismatch for '+k+'; use the environment of the original run')
        tr=extend_references(ids['train'],parts[0],y,a.per_class)
        ids['train']=tr
        print('Nested budget: {} -> {} references; validation and test IDs unchanged'.format(prior['split_sizes']['train'],len(tr)),flush=True)
    if len(tr)<10: raise ValueError('Need at least ten references')
    required=4*len(tr)*sum(map(len,ids.values()))*6
    disk_required=required+len(y)*2*DIM*4+sum(map(len,ids.values()))*(2*DIM+2*(1+FANOUT))*4
    if shutil.disk_usage(out).free<disk_required*1.15: raise OSError(f'Need at least {disk_required*1.15/2**30:.1f} GiB free')
    cache={};features={};t=time.perf_counter()
    nb={k:np.empty((len(v),2,1+FANOUT),np.int32) for k,v in ids.items()}
    full_x=np.lib.format.open_memmap(out/'paper_X.npy',mode='w+',dtype='float32',shape=(len(y),2*DIM))
    for k,v in ids.items():
        np.save(out/f'{k}_ids.npy',v);np.save(out/f'{k}_y.npy',y[v])
        cache[k]=np.lib.format.open_memmap(out/f'{k}_K.npy',mode='w+',dtype='float32',shape=(len(v),len(tr),2,3))
        features[k]=np.zeros((len(v),2*DIM),np.float32)
    stats=[]
    for j,b in enumerate(graphs):
        bt=b.T.tocsr()
        ref=(b[ids['train']]@bt).tocsr()
        reference=Reference(ref)
        h=sketch_map(b.shape[0],DIM,rng)
        # Associativity: (B B^T) H = B (B^T H). Never form all-paper B B^T.
        ctx=(bt@h).toarray()
        for i in range(0,len(y),8192):
            emb=b[i:i+8192]@ctx
            full_x[i:i+len(emb),j*DIM:(j+1)*DIM]=emb/np.maximum(np.linalg.norm(emb,axis=1,keepdims=True),1e-12)
        del ctx
        rowstats={}
        for k,v in ids.items():
            nnz=0
            for i in range(0,len(v),a.block):
                ix=v[i:i+a.block]
                p=(b[ix]@bt).tocsr() if k!='train' else ref[i:i+a.block]
                nnz+=p.nnz
                cache[k][i:i+len(ix),:,j,:]=kernel_block(p,reference)
                features[k][i:i+len(ix),j*DIM:(j+1)*DIM]=full_x[ix,j*DIM:(j+1)*DIM]
                nb[k][i:i+len(ix),j]=neighborhoods(p,ix,j,SEED)
            cache[k].flush();rowstats[k]=int(nnz)
        stats.append(dict(shape=b.shape,incidences=int(b.nnz),profile_nonzeros=rowstats))
        del reference,ref
        print('Completed path',j+1,stats[-1],flush=True)
    for k,f in features.items():np.save(out/f'{k}_X.npy',f)
    full_x.flush()
    for k,n in nb.items():np.save(out/f'{k}_neighbors.npy',n)
    savej(out/'prepared.json',dict(dataset=a.dataset,seed=SEED,paths=['PAP','PRP (shared cited reference)'],source_hashes=source,
        split_sizes={k:len(v) for k,v in ids.items()},original_split_sizes=list(map(len,parts)),stats=stats,settings=dict(per_class=a.per_class,val_n=a.val_n,test_n=a.test_n,block=a.block),
        parent_hash=digest(parent/'prepared.json') if parent is not None else None,
        ids_hash={k:digest(out/f'{k}_ids.npy') for k in ids},cache_bytes=required,prepare_s_excluding_load=time.perf_counter()-t,total_seconds=time.perf_counter()-start,resources=resources()))

def simplex(n):
    return np.array([v for v in itertools.product(range(5),repeat=n) if sum(v)==4],dtype=np.float64)/4

def classify(s,yr,positive=False):
    # Reference columns are in ascending ID order. Stable sort implements the paper's tie rule.
    ii=np.argsort(-s,axis=1,kind='stable')[:,:10].copy()
    top=yr[ii]
    valid=np.take_along_axis(s,ii,axis=1)>0
    pred=[]
    for row,mask in zip(top,valid):
        if positive and mask.any(): row=row[mask]
        labels,inverse,counts=np.unique(row,return_inverse=True,return_counts=True)
        pred.append(row[np.argmax(counts[inverse])])
    return np.asarray(pred),ii

def metrics(y,yr,pred,ii):
    weights=1/np.log2(np.arange(2,12)); dcg=((yr[ii]==y[:,None])*weights).sum(1)
    unique,counts=np.unique(yr,return_counts=True); lookup=dict(zip(unique,counts))
    ideal=np.r_[0,np.cumsum(weights)][[min(10,lookup.get(c,0)) for c in y]]
    return dict(accuracy=float(np.mean(pred==y)),macro_f1=float(f1_score(y,pred,average='macro',labels=np.unique(y),zero_division=0)),
                ndcg10=float(np.mean(np.divide(dcg,ideal,out=np.zeros_like(dcg),where=ideal>0))))

def score(k,w): return np.einsum('qrpc,pc->qr',k,np.asarray(w,np.float32),optimize=False)
def grid_models(k,yr,y):
    unit=simplex(3); paths=simplex(2); result={}
    def quality(s):
        p,i=classify(s,yr);m=metrics(y,yr,p,i);return m['macro_f1'],m['ndcg10']
    theta=[]
    for j in range(2):
        chosen=max(unit,key=lambda v:(*quality(k[:,:,j]@v.astype('f')), -np.count_nonzero(v),v[1]))
        theta.append(chosen)
    for fam,components in [('full',np.array(theta)),('cosine',np.array([[0,0,1]]*2))]:
        candidates=[(p,quality(score(k,components*p[:,None]))) for p in paths]
        u,= [c for c in candidates if c[0][0]==.5]; near=lambda p:-float(((p-.5)**2).sum())
        choices={'uniform':u,'F1':max(candidates,key=lambda x:(*x[1],-np.count_nonzero(x[0]))),
                 'retrieval':max(candidates,key=lambda x:(x[1][1],near(x[0]))),
                 'floor':max([x for x in candidates if x[1][1]>=u[1][1]],key=lambda x:(*x[1],near(x[0])))}
        for key,(p,_) in choices.items():result[f'{fam}_{key}']=(components*p[:,None]).tolist()
        for j,path in enumerate(('PAP','PRP')):
            only=np.zeros_like(components);only[j]=components[j];result[f'{fam}_{path}']=only.tolist()
    result['magnitude_uniform']=np.tile([0.,.5,0.],(2,1)).tolist()
    result['support_uniform']=np.tile([.5,0.,0.],(2,1)).tolist()
    result['all_uniform']=np.full((2,3),1/6).tolist()
    return result

def train_mixture(k,y,device,epochs,seed=SEED):
    # Supervised leave-one-out soft-neighbor loss. Optimize only global simplex weights.
    rng=np.random.default_rng(seed); lab=torch.as_tensor(y,device=device)
    t=nn.Parameter(torch.zeros((2,3),device=device));p=nn.Parameter(torch.zeros(2,device=device))
    opt=torch.optim.Adam([t,p],lr=.03); history=[]
    eligible=np.flatnonzero(np.array([np.sum(y==c)>1 for c in y]))
    if not len(eligible):raise ValueError('No same-class reference pairs for gradient training')
    for _ in range(epochs):
        total=0.
        order=rng.permutation(eligible)
        for ix in np.array_split(order,max(1,(len(order)+63)//64)):
            ind=torch.as_tensor(ix,device=device); x=torch.as_tensor(k[ix],device=device)
            mix=p.softmax(0)[:,None]*t.softmax(1)
            logits=(x*mix).sum((-2,-1))/.1
            selfmask=ind[:,None]==torch.arange(len(y),device=device)[None,:]
            pos=(lab[ind,None]==lab[None,:]) & ~selfmask
            loss=(logits.masked_fill(selfmask,float('-inf')).logsumexp(1)-logits.masked_fill(~pos,float('-inf')).logsumexp(1)).mean()
            opt.zero_grad();loss.backward();opt.step();total+=float(loss.detach())*len(ix)
        history.append(total/len(eligible))
    return (p.softmax(0)[:,None]*t.softmax(1)).detach().cpu().numpy().tolist(),history

class Encoder(nn.Module):
    def __init__(self,classes):
        super().__init__();self.encoder=nn.Sequential(nn.Linear(2*DIM,128),nn.ReLU(),nn.Dropout(.2),nn.Linear(128,64),nn.ReLU());self.head=nn.Linear(64,classes)
    def forward(self,x):
        h=self.encoder(x);return self.head(h),h

def stage_dir(root,name,seed):
    return root/(name if seed==SEED else f'{name}_{seed}')

def fit(a):
    root=a.work; meta=readj(root/'prepared.json'); run=stage_dir(root,'fit',a.fit_seed)
    if a.device=='cuda' and not torch.cuda.is_available():raise RuntimeError('CUDA requested but unavailable')
    run.mkdir(exist_ok=False)
    torch.manual_seed(a.fit_seed); rng=np.random.default_rng(a.fit_seed); device=torch.device(a.device)
    def ld(k):return np.load(root/f'{k}.npy',mmap_mode='r')
    yr=ld('train_y').copy();yv=ld('valid_y'); ks=ld('train_K'); kv=ld('valid_K'); start=time.perf_counter()
    models=grid_models(kv,yr,yv)
    models['soft_neighbor'],hist=train_mixture(ks,yr,device,a.epochs,a.fit_seed)
    classes,yi=np.unique(yr,return_inverse=True)
    model=Encoder(len(classes)).to(device);opt=torch.optim.AdamW(model.parameters(),lr=.003)
    xt=torch.tensor(ld('train_X'),device=device); xv=torch.tensor(ld('valid_X'),device=device);yt=torch.as_tensor(yi,device=device)
    best=-1.; best_epoch=0;log=[]
    for ep in range(a.epochs):
        model.train();perm=rng.permutation(len(yr))
        for i in range(0,len(yr),128):
            ix=torch.as_tensor(perm[i:i+128],device=device);loss=F.cross_entropy(model(xt[ix])[0],yt[ix])
            opt.zero_grad();loss.backward();opt.step()
        model.eval()
        with torch.no_grad():vpred=classes[model(xv)[0].argmax(1).cpu().numpy()]
        val=float(f1_score(yv,vpred,labels=np.unique(yv),average='macro',zero_division=0))
        log.append(val)
        if val>best:
            best,best_epoch=val,ep+1;save_weights(run/'encoder.npz',model)
    han_log=fit_han(root,run,yi,yv,classes,device,a.fit_seed,a.epochs)
    savej(run/'locked.json',dict(prepared_hash=digest(root/'prepared.json'),models=models,classes=classes.tolist(),epochs=a.epochs,
        protocol_seed=SEED,fit_seed=a.fit_seed,soft_neighbor_loss=hist,encoder_val_f1=log,best_epoch=best_epoch,device=a.device,
        torch_version=str(torch.__version__),python=platform.python_version(),checkpoint_hash=digest(run/'encoder.npz'),han_hash=digest(run/'han.npz'),han_val_f1=han_log,resources=resources(),seconds=time.perf_counter()-start))
    print('Locked validation-selected models:',run,flush=True)

def evaluate(a):
    root=a.work;run=stage_dir(root,'fit',a.fit_seed);f=readj(run/'locked.json');out=stage_dir(root,'evaluation',a.fit_seed)
    if f['prepared_hash']!=digest(root/'prepared.json') or f['checkpoint_hash']!=digest(run/'encoder.npz'):raise RuntimeError('Changed input manifest or encoder checkpoint')
    if f['han_hash']!=digest(run/'han.npz'):raise RuntimeError('HAN checkpoint changed since locking')
    out.mkdir(exist_ok=False); start=time.perf_counter()
    def ld(k):return np.load(root/f'{k}.npy',mmap_mode='r')
    yr=ld('train_y');test=ld('test_K');classes=np.asarray(f['classes']);aids=ld('train_ids')
    assert np.all(np.diff(aids)>0)
    arrays={};coverage={};times={}
    for method,w in f['models'].items():
        tick=time.perf_counter()
        pp=[];zz=[];rr=[];cnt=[]
        for i in range(0,len(test),a.block):
            s=score(test[i:i+a.block],w);p,r=classify(s,yr); z,_=classify(s,yr,positive=True)
            pp.extend(p);zz.extend(z);rr.extend(r);cnt.extend((s>0).sum(1))
        arrays[method+'_pred']=np.array(pp);arrays[method+'_positive']=np.array(zz);arrays[method+'_rank']=np.array(rr)
        coverage[method]=dict(zero=int(np.sum(np.array(cnt)==0)),fewer_than_10=int(np.sum(np.array(cnt)<10)))
        times[method]=time.perf_counter()-tick
    tick=time.perf_counter()
    model=Encoder(len(classes));load_weights(run/'encoder.npz',model);model.eval()
    with torch.no_grad():
        logits,h=model(torch.tensor(ld('test_X')));_,ref=model(torch.tensor(ld('train_X')))
        arrays['encoder_pred']=classes[logits.argmax(1).numpy()]
        hn=F.normalize(h);rn=F.normalize(ref);ranks=[]
        for i in range(0,len(h),a.block):ranks.extend(classify((hn[i:i+a.block]@rn.T).numpy(),yr)[1])
        arrays['encoder_rank']=np.array(ranks)
        times['encoder']=time.perf_counter()-tick;tick=time.perf_counter()
        pred,hn,rn=predict_han(root,run,classes)
        arrays['sampled_han_pred']=pred
        arrays['sampled_han_rank']=np.concatenate([np.argsort(-(hn[i:i+a.block]@rn.T).numpy(),axis=1,kind='stable')[:,:10] for i in range(0,len(hn),a.block)])
        times['sampled_han']=time.perf_counter()-tick
        for key in ('encoder','sampled_han'):
            rows=yr[arrays[key+'_rank']]
            arrays[key+'_knn']=np.asarray([max(row,key=lambda c:np.sum(row==c)) for row in rows])
    np.savez_compressed(out/'frozen_predictions.npz',**arrays,reference_ids=aids,query_ids=ld('test_ids'))
    y=ld('test_y');results={}
    for name in [*f['models'],'encoder','sampled_han']:
        ranks=arrays[name+'_rank'];results[name]=metrics(y,yr,arrays[name+'_pred'],ranks)
        if name in f['models']:results[name+'_positive_vote']=metrics(y,yr,arrays[name+'_positive'],ranks)
        else:results[name+'_knn']=metrics(y,yr,arrays[name+'_knn'],ranks)
    result=dict(metrics=results,coverage=coverage,elapsed_seconds=time.perf_counter()-start,queries=len(y),references=len(yr),
                locked_hash=digest(run/'locked.json'),unseen_test_classes=np.setdiff1d(y,yr).tolist(),observed_test_class_count=len(np.unique(y)),resources=resources(),method_eval_seconds_excluding_prepare_fit=times)
    savej(out/'metrics.json',result);print(json.dumps(result,indent=2))

if __name__=='__main__':
    cli=argparse.ArgumentParser();cli.add_argument('stage',choices=['prepare','fit','evaluate']);cli.add_argument('--dataset',choices=['toy','aminer','mag'],default='mag')
    cli.add_argument('--root',type=Path,default=Path('.'));cli.add_argument('--work',type=Path,required=True);cli.add_argument('--block',type=int,default=64)
    cli.add_argument('--per-class',type=int,default=12);cli.add_argument('--val-n',type=int,default=2048);cli.add_argument('--test-n',type=lambda x:None if x=='all' else int(x),default=4096,help='MAG only: integer budget or all for the entire chronological test set')
    cli.add_argument('--device',choices=['cuda','cpu'],default='cpu');cli.add_argument('--epochs',type=int,default=40);cli.add_argument('--threads',type=int,default=2)
    cli.add_argument('--fit-seed',type=int,default=SEED,help='Changes fit stochasticity only; split and sketch remain fixed.')
    cli.add_argument('--extend-from',type=Path,help='Parent MAG run with 12 references per class; extend to 24.')
    a=cli.parse_args()
    if min(a.block,a.per_class,a.val_n,a.test_n if a.test_n is not None else 1,a.epochs,a.threads)<1 or a.fit_seed<0:cli.error('Budgets must be positive; fit seed must be nonnegative')
    torch.set_num_threads(a.threads)
    dict(prepare=prepare,fit=fit,evaluate=evaluate)[a.stage](a)
