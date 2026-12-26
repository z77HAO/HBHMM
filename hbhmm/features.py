from __future__ import annotations
from dataclasses import dataclass
import numpy as np
from sklearn.decomposition import PCA


def _safe_acf1(x: np.ndarray) -> float:
    x=np.asarray(x,float)
    if len(x)<3 or np.std(x[:-1])<1e-12 or np.std(x[1:])<1e-12: return 0.0
    return float(np.corrcoef(x[:-1],x[1:])[0,1])


def _hard_path_features(g: np.ndarray):
    path=np.argmax(g,axis=1); K=g.shape[1]
    dwell=np.zeros(K); selfp=np.zeros(K); intervals=np.zeros(K)
    for k in range(K):
        pos=np.flatnonzero(path==k)
        if len(pos)==0: continue
        runs=[]; run=1
        for i in range(1,len(pos)):
            if pos[i]==pos[i-1]+1: run+=1
            else: runs.append(run); run=1
        runs.append(run); dwell[k]=np.mean(runs)
        den=np.sum(path[:-1]==k)
        selfp[k]=(np.sum((path[:-1]==k)&(path[1:]==k))/den) if den else 0.0
        starts=pos[np.r_[True, np.diff(pos)>1]]
        intervals[k]=np.mean(np.diff(starts)) if len(starts)>1 else 0.0
    switch=float(np.mean(path[1:]!=path[:-1])) if len(path)>1 else 0.0
    counts=np.zeros((K,K),float)
    for a,b in zip(path[:-1],path[1:]): counts[a,b]+=1
    rs=counts.sum(1,keepdims=True); A=np.divide(counts,rs,out=np.zeros_like(counts),where=rs>0)
    occ=np.bincount(path,minlength=K).astype(float); occ/=max(occ.sum(),1)
    entropy=0.0
    for k in range(K):
        p=A[k]; nz=p>0
        entropy += occ[k]*(-np.sum(p[nz]*np.log(p[nz])))
    return dwell,selfp,intervals,switch,float(entropy)


def temporal_summary(g: np.ndarray, prefix='state') -> tuple[np.ndarray,list[str]]:
    g=np.asarray(g,float)
    if g.ndim!=2 or not np.isfinite(g).all(): raise ValueError('latent sequence must be finite T x K')
    if len(g)<1 or g.shape[1]<1 or np.any(g<0) or not np.allclose(g.sum(1),1,atol=1e-5): raise ValueError('Expected normalized nonnegative responsibilities')
    rs=g.sum(1,keepdims=True); g=np.divide(g,rs,out=np.full_like(g,1/g.shape[1]),where=rs>1e-12)
    K=g.shape[1]; dwell,selfp,intervals,switch,entropy=_hard_path_features(g)
    vals=[]; names=[]
    for k in range(K):
        for suffix,v in [
            ('FO',g[:,k].mean()),('SD',g[:,k].std(ddof=0)),('ACF1',_safe_acf1(g[:,k])),
            ('DT',dwell[k]),('SELF',selfp[k]),('INT',intervals[k])]:
            names.append(f'{prefix}{k+1}_{suffix}'); vals.append(float(v))
    vals += [entropy,switch]
    names += [f'{prefix}_entropy_rate',f'{prefix}_switch_rate']
    return np.asarray(vals,float),names


def _weighted_state_block(y: np.ndarray, g: np.ndarray, mode: str) -> np.ndarray:
    y=np.asarray(y,float); g=np.asarray(g,float)
    if len(y)!=len(g):
        raise ValueError('Observation/latent lengths differ; explicit alignment is required')
    K=g.shape[1]; blocks=[]
    iu=np.triu_indices(y.shape[1],k=0)
    for k in range(K):
        w=np.clip(g[:,k],0,None); sw=w.sum()
        if sw<1e-8:
            mu=np.zeros(y.shape[1]); var=np.zeros(y.shape[1]); cov=np.zeros((y.shape[1],y.shape[1]))
        else:
            mu=(w[:,None]*y).sum(0)/sw
            yc=y-mu
            var=(w[:,None]*(yc*yc)).sum(0)/sw
            if mode=='mean_cov': cov=(yc.T*w)@yc/sw
        blocks.append(mu)
        if mode == 'mean_diagvar': blocks.append(var)
        if mode=='mean_cov': blocks.append(cov[iu])
    return np.concatenate(blocks).astype(float)


@dataclass
class LatentFeatureEncoder:
    spatial_mode: str='mean_cov'
    spatial_pca: int=120
    seed: int=42
    prefix: str='state'
    pca: PCA|None=None
    temporal_names: list[str]|None=None
    spatial_dim_raw: int=0

    def fit_transform(self, latents, observations):
        if len(latents)!=len(observations): raise ValueError("Subject counts differ")
        if any(len(g)!=len(y) for g,y in zip(latents,observations)): raise ValueError("Temporal alignment differs")
        T=[]; R=[]
        for g,y in zip(latents,observations):
            t,n=temporal_summary(g,self.prefix); T.append(t); self.temporal_names=n
            if self.spatial_mode!='none': R.append(_weighted_state_block(y,g,self.spatial_mode))
        Xt=np.vstack(T)
        if self.spatial_mode=='none': return Xt,list(self.temporal_names)
        Xr=np.vstack(R); self.spatial_dim_raw=Xr.shape[1]
        nc=min(int(self.spatial_pca),Xr.shape[0]-1,Xr.shape[1])
        if nc<1: return Xt,list(self.temporal_names)
        self.pca=PCA(n_components=nc,svd_solver='randomized',random_state=self.seed)
        Xs=self.pca.fit_transform(Xr)
        names=list(self.temporal_names)+[f'{self.prefix}_spatialPC{i+1}' for i in range(nc)]
        return np.c_[Xt,Xs],names

    def transform(self, latents, observations):
        if len(latents)!=len(observations): raise ValueError("Subject counts differ")
        if any(len(g)!=len(y) for g,y in zip(latents,observations)): raise ValueError("Temporal alignment differs")
        T=[];R=[]
        for g,y in zip(latents,observations):
            t,_=temporal_summary(g,self.prefix); T.append(t)
            if self.spatial_mode!='none': R.append(_weighted_state_block(y,g,self.spatial_mode))
        Xt=np.vstack(T)
        if self.spatial_mode=='none' or self.pca is None: return Xt
        return np.c_[Xt,self.pca.transform(np.vstack(R))]


def encode_one_dynamics(gtr,gte,ytr,yte,prefix,spatial_mode='mean_cov',spatial_pca=120,seed=42):
    enc=LatentFeatureEncoder(spatial_mode=spatial_mode,spatial_pca=spatial_pca,seed=seed,prefix=prefix)
    Xtr,names=enc.fit_transform(gtr,ytr); Xte=enc.transform(gte,yte)
    return Xtr,Xte,names,enc


def encode_two_dynamics(atr,ate,btr,bte,ytr,yte,spatial_mode='mean_cov',spatial_pca=80,seed=42):
    Xa,Xae,na,_=encode_one_dynamics(atr,ate,ytr,yte,'power',spatial_mode,spatial_pca,seed)
    Xb,Xbe,nb,_=encode_one_dynamics(btr,bte,ytr,yte,'fc',spatial_mode,spatial_pca,seed+1)
    return np.c_[Xa,Xb],np.c_[Xae,Xbe],na+nb
