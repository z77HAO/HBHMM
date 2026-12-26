"""One HBHMM fit per site split, several source-selected binary readouts.

The generative model is unchanged. Separate model/raw-feature caches avoid
retraining it for classifier, feature-PCA, block-fusion or weight changes.
"""
from __future__ import annotations
import argparse,hashlib,inspect,json,math,os,platform,time,uuid
from dataclasses import asdict
from importlib.metadata import version
from numbers import Real
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score,average_precision_score,balanced_accuracy_score
from .data import load_manifest,load_split_file,load_timeseries,SourceOnlyPCATransform,safe_corrcoef
from .core import HBHMMV22Config,fit_hbhmm_v22,derived_draws_v22
from .fast_decode import decode_global
from .readout import raw_blocks,ReadoutTransformer,fit_classifier

GEN_DEFAULTS=dict(method='hbhmm',K=7,D=20,seed=42,steps=3000,batch_size=16,lr=.005,
    restarts=3,draws=128,device='cpu',guide='normal',guide_rank=10,
    pc_U_A=.75,pc_alpha_A=.05,pc_U_mu=.5,pc_alpha_mu=.05,
    pca_points_per_site=20000,subject_normalization='zscore',pca_site_sampling='balanced_subsample')
READ_DEFAULTS=dict(spatial_pca=20,fusion_alpha=.5,C_grid=[.01,.1,1,10,100],
    weightings=['class','site_class'],primary_family='hbhmm',draw_chunk=16,subject_batch=8)
FAMILIES=dict(hbhmm=['soft','dynamic'],hybrid=['fusion_soft','fusion_dynamic'],
    static=['static'],selected=['soft','dynamic','fusion_soft','fusion_dynamic'])
RECIPES=['soft','dynamic','fusion_soft','fusion_dynamic','static']


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for b in iter(lambda:stream.read(1024*1024),b''):h.update(b)
    return h.hexdigest()


def digest(obj):
    return hashlib.sha256(json.dumps(obj,sort_keys=True,allow_nan=False).encode()).hexdigest()


def write_json(path,obj):
    path=Path(path);tmp=path.with_name('j_'+uuid.uuid4().hex[:8]+'.tmp')
    with tmp.open('w',encoding='utf8') as f:
        json.dump(obj,f,indent=2,ensure_ascii=False,allow_nan=False);f.flush();os.fsync(f.fileno())
    os.replace(tmp,path)


def save_npz(path,**values):
    path=Path(path);tmp=path.with_name('n_'+uuid.uuid4().hex[:8]+'.tmp')
    with tmp.open('wb') as f:
        np.savez_compressed(f,**values);f.flush();os.fsync(f.fileno())
    os.replace(tmp,path)


def config_checked(obj):
    unknown=set(obj)-set(GEN_DEFAULTS)-set(READ_DEFAULTS)
    if unknown:raise ValueError(f'Unsupported configuration fields: {sorted(unknown)}')
    c={**GEN_DEFAULTS,**READ_DEFAULTS,**obj}
    for k in ['K','D','steps','batch_size','restarts','draws','guide_rank','pca_points_per_site',
              'spatial_pca','draw_chunk','subject_batch']:
        if isinstance(c[k],bool) or not isinstance(c[k],int) or c[k]<(2 if k=='K' else 1):
            raise ValueError(f'{k}: invalid positive integer')
    if isinstance(c['seed'],bool) or not isinstance(c['seed'],int) or c['seed']<0:raise ValueError('Invalid seed')
    if c['method'] not in ['hbhmm','shared']:raise ValueError('method must be hbhmm or shared')
    if c['guide'] not in ['normal','lowrank']:raise ValueError('Invalid guide')
    if c['subject_normalization'] not in ['center','zscore']:raise ValueError('Invalid subject normalization')
    if c['pca_site_sampling'] not in ['balanced_subsample','weighted_all']:raise ValueError('Invalid PCA sampling')
    if c['primary_family'] not in FAMILIES:raise ValueError('Invalid primary family')
    if not math.isfinite(c['lr']) or c['lr']<=0:raise ValueError('Invalid learning rate')
    if not 0<c['fusion_alpha']<1:raise ValueError('fusion_alpha must be in (0,1)')
    if not isinstance(c['C_grid'],(list,tuple)) or not c['C_grid'] or any(
        isinstance(x,bool) or not isinstance(x,Real) or not math.isfinite(x) or x<=0 for x in c['C_grid']):
        raise ValueError('C grid must contain finite positive real numbers, excluding bool/string')
    if len(set(c['C_grid']))!=len(c['C_grid']):raise ValueError('Duplicate C values')
    if not c['weightings'] or len(set(c['weightings']))!=len(c['weightings']) or not set(c['weightings'])<={'class','site_class'}:
        raise ValueError('Invalid weighting modes')
    return c


def check_sites(records):
    for site in {r.site for r in records}:
        if {r.label for r in records if r.site==site}!={0,1}:raise ValueError(f'{site}: both labels required')


def check_fold_name(name):
    reserved={'CON','PRN','AUX','NUL'}|{f'{prefix}{i}' for prefix in ['COM','LPT'] for i in range(1,10)}
    if not isinstance(name,str) or not name or name in {'.','..'} or Path(name).name!=name or name.endswith((' ','.')):
        raise ValueError('Unsafe fold name')
    if any(ch in '<>:"/\\|?*' or ord(ch)<32 for ch in name) or name.split('.')[0].upper() in reserved:
        raise ValueError('Unsafe fold name')


def prepare_output(outdir,model_cache,resume):
    """Check existing contents before creating either run or cache directories."""
    out=Path(outdir).resolve()
    root=Path(model_cache).resolve() if model_cache is not None else out/'cache'
    if root==out or out.is_relative_to(root):
        raise ValueError('Model cache cannot equal or contain the output directory')
    if out.exists() and not out.is_dir():raise NotADirectoryError(out)
    request=out/'request.json'
    if request.exists():
        if not request.is_file():raise ValueError('request.json must be a file')
        if not resume:raise FileExistsError('Output exists: explicitly use --resume with unchanged settings')
    elif resume:
        raise ValueError('--resume requires an existing classification request.json')
    elif out.exists():
        # A preexisting cache (including a named nested cache) is the sole
        # permitted content of a fresh output directory. All other files fail.
        def cache_only(directory):
            for child in directory.iterdir():
                resolved=child.resolve()
                if resolved==root and child.is_dir():continue
                if root.is_relative_to(resolved) and child.is_dir() and not child.is_symlink():
                    if cache_only(child):continue
                return False
            return True
        if not cache_only(out):raise FileExistsError('Output is not empty')
    out.mkdir(parents=True,exist_ok=True)
    return out,root


class Caches:
    def __init__(self,root):
        self.root=Path(root);self.root.mkdir(parents=True,exist_ok=True);self.hashes={};self.events=[]
        self.versions={p:version(p) for p in ['numpy','scipy','pandas','torch','pyro-ppl','scikit-learn','joblib']}
        self.core_data={p:sha(Path(__file__).parent/p) for p in ['core.py','data.py']}

    def records_signature(self,records,refresh=False):
        rows=[]
        for r in records:
            if refresh or r.path not in self.hashes:self.hashes[r.path]=sha(r.path)
            rows.append(dict(record=asdict(r),sha256=self.hashes[r.path]))
        return digest(rows)  # Ordered IDs are part of the fit/randomization protocol.

    def model(self,train,cfg):
        gen={k:cfg[k] for k in GEN_DEFAULTS}
        binding=dict(gen=gen,train_signature=self.records_signature(train),
            core_data_sha256=self.core_data,versions=self.versions,python=platform.python_version(),
            torch_threads=torch.get_num_threads(),
            fit_driver_sha256=hashlib.sha256(inspect.getsource(Caches.model).encode()).hexdigest())
        key=digest(binding);unit=self.root/'models'/key[:24];unit.mkdir(parents=True,exist_ok=True)
        marker=unit/'complete.json'
        if marker.exists():
            m=json.loads(marker.read_text(encoding='utf8'))
            if m['binding']!=binding:raise ValueError('Model cache binding mismatch')
            attempt=m['attempt']
            if Path(attempt).name!=attempt or not attempt.startswith('try_'):raise ValueError('Invalid cache path')
            folder=unit/attempt
            required={'preprocess.joblib','preprocess_summary.json','fit/config.json','fit/fit_summary.json','fit/posterior_draws.pt'}
            if set(m['artifacts'])!=required:raise ValueError('Incomplete model artifact list')
            for relative,expected in m['artifacts'].items():
                if relative not in ['preprocess.joblib','preprocess_summary.json','fit/config.json','fit/fit_summary.json','fit/posterior_draws.pt']:
                    raise ValueError('Unknown model artifact')
                if sha(folder/relative)!=expected:raise ValueError('Model artifact changed')
            tx=joblib.load(folder/'preprocess.joblib')
            self.events.append(dict(kind='model',action='loaded',key=key,path=str(folder)))
            return key,folder,tx
        n=1
        while (unit/f'try_{n:04}').exists():n+=1
        folder=unit/f'try_{n:04}';folder.mkdir();write_json(folder/'binding.json',binding)
        tx=SourceOnlyPCATransform(cfg['D'],cfg['pca_points_per_site'],cfg['seed'],
            subject_normalization=cfg['subject_normalization'],pca_site_sampling=cfg['pca_site_sampling']).fit(train)
        joblib.dump(tx,folder/'preprocess.joblib');write_json(folder/'preprocess_summary.json',tx.summary_)
        ys=[x.astype('float32') for x in tx.transform(train)]
        sites=sorted({r.site for r in train});smap={s:i for i,s in enumerate(sites)}
        adapt=cfg['method']=='hbhmm'
        mc=HBHMMV22Config(K=cfg['K'],D=cfg['D'],sites=sites,adapt_A=adapt,adapt_mu=adapt,
            guide_type=cfg['guide'],guide_rank=cfg['guide_rank'],pc_U_A=cfg['pc_U_A'],pc_alpha_A=cfg['pc_alpha_A'],
            pc_U_mu=cfg['pc_U_mu'],pc_alpha_mu=cfg['pc_alpha_mu'])
        print(f'FIT model K={cfg["K"]}, D={cfg["D"]}, N={len(train)}, seed={cfg["seed"]}',flush=True)
        t=time.perf_counter()
        fit_hbhmm_v22(ys,[smap[r.site] for r in train],mc,folder/'fit',steps=cfg['steps'],
            batch_size=cfg['batch_size'],lr=cfg['lr'],seed=cfg['seed'],restarts=cfg['restarts'],
            device=cfg['device'],n_posterior_draws=cfg['draws'])
        artifacts=['preprocess.joblib','preprocess_summary.json','fit/config.json','fit/fit_summary.json','fit/posterior_draws.pt']
        write_json(marker,dict(binding=binding,attempt=folder.name,
            artifacts={p:sha(folder/p) for p in artifacts},seconds=time.perf_counter()-t))
        self.events.append(dict(kind='model',action='trained',key=key,path=str(folder)))
        return key,folder,tx

    def blocks(self,train,test,cfg):
        model_key,folder,tx=self.model(train,cfg)
        binding=dict(model_key=model_key,train_signature=self.records_signature(train),
            fitted_artifacts={p:sha(folder/p) for p in ['preprocess.joblib','fit/config.json','fit/posterior_draws.pt']},
            test_signature=self.records_signature(test),draw_chunk=cfg['draw_chunk'],subject_batch=cfg['subject_batch'],
            code={p:sha(Path(__file__).parent/p) for p in ['fast_decode.py','readout.py','features.py','classification.py']})
        key=digest(binding);unit=self.root/'blocks'/key[:24];unit.mkdir(parents=True,exist_ok=True)
        marker=unit/'complete.json';file=unit/'blocks.npz'
        if marker.exists():
            m=json.loads(marker.read_text(encoding='utf8'))
            if m['binding']!=binding or sha(file)!=m['sha256']:raise ValueError('Raw feature cache mismatch')
            with np.load(file,allow_pickle=False) as z:
                a={k:z['train_'+k].copy() for k in ['soft','temporal','spatial','static']}
                b={k:z['test_'+k].copy() for k in ['soft','temporal','spatial','static']}
            self.events.append(dict(kind='blocks',action='loaded',key=key))
            return a,b
        _,draws=derived_draws_v22(folder/'fit',device='cpu')
        def inputs(records):
            obs=[];fc=[]
            for r in records:
                raw=load_timeseries(r);obs.append(tx.transform_array(raw).astype('float32'))
                corr=safe_corrcoef(raw);v=corr[np.triu_indices(r.n_rois,1)]
                fc.append(np.arctanh(np.clip(v,-1+1e-6,1-1e-6)))
            return obs,np.vstack(fc)
        ya,fa=inputs(train);yb,fb=inputs(test)
        gammas=decode_global(ya+yb,draws,draw_chunk=cfg['draw_chunk'],subject_batch=cfg['subject_batch'])
        a=raw_blocks(gammas[:len(train)],ya,fa);b=raw_blocks(gammas[len(train):],yb,fb)
        save_npz(file,**{'train_'+k:v for k,v in a.items()},**{'test_'+k:v for k,v in b.items()})
        write_json(marker,dict(binding=binding,sha256=sha(file)))
        self.events.append(dict(kind='blocks',action='built',key=key))
        return a,b


def rank_key(row):
    return (row['source_macro_AUC'],-RECIPES.index(row['recipe']),
            row['weighting']=='class',-abs(math.log10(row['C'])),-row['C'])


def choose(rows,family):
    return max([r for r in rows if r['recipe'] in FAMILIES[family]],key=rank_key)


def write_metrics(predictions,directory,label):
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=True)
    p=pd.DataFrame(predictions);p.to_csv(directory/'oof_predictions.csv',index=False)
    rows=[dict(site=s,n=len(g),AUC=roc_auc_score(g.y,g.prob),AP=average_precision_score(g.y,g.prob),
        Balanced_ACC=balanced_accuracy_score(g.y,g.prob>=.5)) for s,g in p.groupby('site')]
    metrics=pd.DataFrame(rows);metrics.to_csv(directory/'site_metrics.csv',index=False)
    pd.DataFrame([dict(method=label,n_subjects=len(p),n_sites=len(metrics),site_macro_AUC=metrics.AUC.mean(),
        site_macro_AP=metrics.AP.mean(),site_macro_Balanced_ACC=metrics.Balanced_ACC.mean(),
        pooled_AUC=roc_auc_score(p.y,p.prob))]).to_csv(directory/'summary.csv',index=False)


def run(manifest,splits,config,outdir,*,model_cache=None,source_only=False,outer_folds=None,
        inner_sites=0,resume=False,threads=1):
    cfg=config_checked(config)
    if threads<1 or inner_sites<0:raise ValueError('Invalid thread/site count')
    if not source_only and (outer_folds or inner_sites):raise ValueError('Final evaluation requires all outer and inner folds')
    torch.set_num_threads(threads)
    recs=load_manifest(manifest);check_sites(recs);_,folds=load_split_file(splits,recs)
    if len(folds)<3:raise ValueError('At least three sites required')
    for name,_,_ in folds:check_fold_name(name)
    if outer_folds and not set(outer_folds)<={x[0] for x in folds}:raise ValueError('Unknown outer fold')
    out,cache_root=prepare_output(outdir,model_cache,resume)
    cache=Caches(cache_root)
    # Hash only training sources of requested outer folds. A source-only run
    # never opens the excluded outer target scans, including on resume.
    source_signatures={name:cache.records_signature(source,refresh=True)
        for name,source,_ in folds if not outer_folds or name in outer_folds}
    request=dict(config=cfg,manifest_sha256=sha(manifest),splits_sha256=sha(splits),threads=threads,
        source_only=source_only,outer_folds=outer_folds,inner_sites=inner_sites,
        model_cache=str(cache.root.resolve()),versions=cache.versions,source_signatures=source_signatures,
        code={p.name:sha(p) for p in Path(__file__).parent.glob('*.py')})
    request_path=out/'request.json'
    if request_path.exists():
        if not resume:raise FileExistsError('Output exists: explicitly use --resume with unchanged settings')
        if json.loads(request_path.read_text(encoding='utf8'))!=request:raise ValueError('Resume settings/code/data protocol differ')
    else:write_json(request_path,request)
    protocol=dict(status='running',method='HBHMM with source-selected readout; hybrid includes StaticFC',
        primary=cfg['primary_family'],outer='LOSO',threshold=.5,source_only=source_only,
        family_definitions=FAMILIES,request_sha256=digest(request),folds={},cache_events=[])
    write_json(out/'protocol.json',protocol)
    tuning=[];all_summaries=[];preds={f:[] for f in FAMILIES};selections={}
    try:
        for fi,(name,source,target) in enumerate(folds):
            if outer_folds and name not in outer_folds:continue
            source_signature=cache.records_signature(source,refresh=True)
            sites=sorted({r.site for r in source});used=sites
            if inner_sites and len(sites)>inner_sites:
                used=sorted(np.random.default_rng(cfg['seed']).choice(sites,inner_sites,replace=False).tolist())
            fold_dir=out/name;fold_dir.mkdir(exist_ok=True)
            protocol['folds'][name]=dict(source_ids=[r.subject_id for r in source],
                excluded_outer_test_ids=[r.subject_id for r in target],source_signature=source_signature,
                validation_sites=used,inner=[])
            for site in used:
                ji=sites.index(site);tr=[r for r in source if r.site!=site];va=[r for r in source if r.site==site]
                local=dict(cfg,seed=cfg['seed']+1009*fi+100003+ji)
                a,b=cache.blocks(tr,va,local)
                transformer=ReadoutTransformer(spatial_pca=cfg['spatial_pca'],seed=local['seed'],fusion_alpha=cfg['fusion_alpha']).fit(a)
                xa,xb=transformer.transform(a),transformer.transform(b)
                protocol['folds'][name]['inner'].append(dict(site=site,seed=local['seed'],
                    train_ids=[r.subject_id for r in tr],validation_ids=[r.subject_id for r in va]))
                for recipe in RECIPES:
                    for weighting in cfg['weightings']:
                        for C in cfg['C_grid']:
                            model=fit_classifier(xa[recipe],np.array([r.label for r in tr]),
                                np.array([r.site for r in tr]),C,weighting,local['seed'])
                            q=model.predict_proba(xb[recipe])[:,1]
                            tuning.append(dict(fold=name,inner_site=site,recipe=recipe,weighting=weighting,C=float(C),
                                AUC=roc_auc_score([r.label for r in va],q)))
                pd.DataFrame(tuning).to_csv(out/'inner_tuning.csv',index=False)
                protocol['cache_events']=cache.events;write_json(out/'protocol.json',protocol)
            frame=pd.DataFrame([r for r in tuning if r['fold']==name])
            summary=frame.groupby(['recipe','weighting','C'],as_index=False).agg(
                source_macro_AUC=('AUC','mean'),n_inner_sites=('inner_site','nunique'))
            summary['fold']=name;rows=summary.to_dict('records');all_summaries.extend(rows)
            picked={family:choose(rows,family) for family in FAMILIES};selections[name]=picked
            write_json(fold_dir/'selection.json',picked)
            pd.DataFrame(all_summaries).to_csv(out/'source_summary.csv',index=False)
            write_json(out/'selected_readouts.json',selections)
            if not source_only:
                local=dict(cfg,seed=cfg['seed']+1009*fi)
                a,b=cache.blocks(source,target,local)
                transformer=ReadoutTransformer(spatial_pca=cfg['spatial_pca'],seed=local['seed'],fusion_alpha=cfg['fusion_alpha']).fit(a)
                xa,xb=transformer.transform(a),transformer.transform(b);joblib.dump(transformer,fold_dir/'readout.joblib')
                for family,pick in picked.items():
                    model=fit_classifier(xa[pick['recipe']],np.array([r.label for r in source]),
                        np.array([r.site for r in source]),pick['C'],pick['weighting'],local['seed'])
                    q=model.predict_proba(xb[pick['recipe']])[:,1];joblib.dump(model,fold_dir/f'{family}_classifier.joblib')
                    for r,p in zip(target,q):
                        preds[family].append(dict(subject_id=r.subject_id,site=r.site,y=r.label,prob=float(p),
                            threshold=.5,fold=name,K=cfg['K'],D=cfg['D'],recipe=pick['recipe'],weighting=pick['weighting'],C=pick['C']))
                    folder=out/family;folder.mkdir(exist_ok=True)
                    pd.DataFrame(preds[family]).to_csv(folder/'oof_predictions.csv',index=False)
            if cache.records_signature(source,refresh=True)!=source_signature:raise ValueError('Source data changed during run')
            print(f'{name}: source-selected {picked[cfg["primary_family"]]}',flush=True)
            protocol['cache_events']=cache.events;write_json(out/'protocol.json',protocol)
        if not source_only:
            for family,pred in preds.items():
                if len(pred)!=len(recs) or len({r['subject_id'] for r in pred})!=len(recs):raise ValueError('Incomplete OOF coverage')
                write_metrics(pred,out/family,'HBHMM readout '+family)
            write_metrics(preds[cfg['primary_family']],out,'HBHMM primary '+cfg['primary_family'])
        protocol['status']='complete';protocol['completed_outer_folds']=len(selections)
        protocol['cache_events']=cache.events;write_json(out/'protocol.json',protocol)
    except BaseException as e:
        protocol['status']='failed';protocol['error']=str(e);protocol['cache_events']=cache.events
        write_json(out/'protocol.json',protocol);raise
    return protocol


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ['manifest','splits','config','outdir']:p.add_argument('--'+k,required=True)
    p.add_argument('--model-cache');p.add_argument('--source-only',action='store_true')
    p.add_argument('--outer-fold',nargs='+');p.add_argument('--inner-sites',type=int,default=0)
    p.add_argument('--resume',action='store_true');p.add_argument('--threads',type=int,default=1)
    a=p.parse_args();config=json.loads(Path(a.config).read_text(encoding='utf-8-sig'))
    run(a.manifest,a.splits,config,a.outdir,model_cache=a.model_cache,source_only=a.source_only,
        outer_folds=a.outer_fold,inner_sites=a.inner_sites,resume=a.resume,threads=a.threads)


if __name__=='__main__':main()
