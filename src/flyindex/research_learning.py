from __future__ import annotations
from dataclasses import replace
import hashlib
import json
import time
import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits
from .config import ROOT,Config,save_json
from .brain import FlyBrain, MODEL_VERSION
from .learning import train_agent
from .research_workload import OUT,reward_matrix

VARIANTS=('dqn_mlp','flywire','shuffled','disconnected')

def apply_encoder(raw,encoder):
    standardized=np.clip((raw-encoder['mean'])/encoder['scale'],-10,10)
    return np.clip(((standardized-encoder['pca_mean'])@encoder['projection'])/encoder['pca_scale'],-10,10).astype(np.float32)

def features(config,contexts,variant):
    if variant=='dqn_mlp':
        return contexts
    cache=OUT/'cache';cache.mkdir(exist_ok=True)
    models=OUT/'models';models.mkdir(exist_ok=True)
    source=json.loads((ROOT/'data/connectome/source.json').read_text())
    signature=hashlib.sha256(b''.join(contexts[k].tobytes() for k in contexts)+source['commit'].encode()+str(MODEL_VERSION).encode()+b'event-v1').hexdigest()[:16]
    path=cache/f'features-{variant}-{signature}.npz'
    if path.exists():
        print(f'Research {variant}: cached features',flush=True)
        with np.load(path) as saved:
            return {k:saved[k] for k in contexts}
    brain=FlyBrain(Config(),variant,propagation='event')
    raw={};activity=[];start=time.perf_counter()
    for split,x in contexts.items():
        values=[]
        for i,context in enumerate(x):
            tick=time.perf_counter()
            value,stats=brain.encode(context)
            activity.append({'split':split,'context':i,'encode_seconds':time.perf_counter()-tick,**stats})
            values.append(value)
            if i%16==0 or i+1==len(x):
                print(f'Research {variant}/{split}: {i+1}/{len(x)}; elapsed={time.perf_counter()-start:.1f}s',flush=True)
        raw[split]=np.asarray(values,np.float32)
    mean=raw['train'].mean(0);scale=np.maximum(raw['train'].std(0),.1)
    norm={k:np.clip((x-mean)/scale,-10,10) for k,x in raw.items()}
    pca_mean=norm['train'].mean(0)
    with threadpool_limits(limits=2):
        _,singular,vt=np.linalg.svd(norm['train']-pca_mean,full_matrices=False)
        projection=vt[:32].T.astype(np.float32)
        pca_scale=np.maximum(((norm['train']-pca_mean)@projection).std(0),.1)
        encoder={'mean':mean,'scale':scale,'pca_mean':pca_mean,'projection':projection,'pca_scale':pca_scale}
        transformed={k:apply_encoder(x,encoder) for k,x in raw.items()}
    np.savez_compressed(models/f'encoder-{variant}.npz',**encoder)
    np.savez_compressed(path,**transformed)
    pd.DataFrame(activity).to_csv(OUT/f'activity-{variant}.csv',index=False)
    brain.metadata.update({'signature':signature,'feature_seconds':time.perf_counter()-start,'pca_components':32,'pca_explained_variance_fraction':float(np.sum(singular[:32]**2)/np.sum(singular**2)),'feature_training_rows':len(raw['train']),'common_poisson_seed':Config().brain_seed+2})
    save_json(OUT/f'brain-{variant}.json',brain.metadata)
    return transformed

def train_models(config,contexts,records,table):
    reward_splits=reward_matrix(config,records,table['costs'],table['sizes'])
    model_config=replace(Config(),steps=config.steps,seeds=config.seeds)
    training=[];models={};representations={}
    for variant in VARIANTS:
        representations[variant]=features(config,contexts,variant)
        models[variant]={}
        for seed in config.seeds:
            model,stats=train_agent(model_config,variant,seed,representations[variant],reward_splits,output_dir=OUT/'models')
            stats['study_config_fingerprint']=config.fingerprint()
            stats['study_config']=config.dump()
            stats['legacy_config_fingerprint_note']='config_fingerprint identifies the shared RL hyperparameter container; study_config identifies the actual TPC-H experiment'
            save_json(OUT/'models'/f'{variant}-{seed}.json',stats)
            models[variant][seed]=model
            training.append(stats)
    save_json(OUT/'training.json',training)
    return representations,models,reward_splits

def q_values(model,observations):
    with torch.inference_mode():
        return model.q_net(torch.as_tensor(observations,dtype=torch.float32,device=model.device)).cpu().numpy()

def shortlist(scores,k,incumbent=None):
    """Budget counts include the empty configuration and optional incumbent.

    The top model action is always retained, providing a monotone reward guard
    for static selection with exact optimizer evaluation.
    """
    if k<2:
        raise ValueError('Need at least two slots for proposal and no-index guard')
    ranking=np.argsort(-np.asarray(scores),kind='stable')
    result=[int(ranking[0]),0]
    if incumbent is not None:
        result.append(int(incumbent))
    result=list(dict.fromkeys(result))
    if len(result)>k:
        raise ValueError('Budget too small for proposal, empty and incumbent')
    for action in ranking:
        if int(action) not in result:
            result.append(int(action))
        if len(result)>=min(k,len(scores)):
            break
    return np.asarray(result,dtype=int)
