from __future__ import annotations
import json
import numpy as np
from .config import ROOT,save_json
from .workload import make_contexts,rewards

def train_all(config,table,contexts):
    from .brain import make_features
    from .learning import train_agent,project_readout
    features={'dqn_mlp':contexts}
    for variant in ('flywire','shuffled','disconnected'):
        features[variant]=project_readout(make_features(config,contexts,variant),variant)
    reward_splits={k:rewards(x,table['costs'],table['sizes'],config) for k,x in contexts.items()}
    models={};training=[]
    for variant in ('dqn_mlp','flywire','shuffled','disconnected'):
        models[variant]={}
        for seed in config.seeds:
            model,stats=train_agent(config,variant,seed,features[variant],reward_splits)
            models[variant][seed]=model
            training.append(stats)
    return features,models,training

def run(config,physical=True):
    from .database import start,initialize_data,collect_costs
    from .evaluation import evaluate,physical_measure,write_benchmark,manifest
    from .report import generate_report
    from .deployment import recommend
    save_json(ROOT/'artifacts/config.json',config.dump())
    start(config)
    initialize_data(config)
    table=collect_costs(config)
    contexts=make_contexts(config)
    np.savez_compressed(ROOT/'artifacts/contexts.npz',**contexts)
    features,models,training=train_all(config,table,contexts)
    frame,predictions,selected=evaluate(config,table,contexts,features,models,training)
    if physical:
        physical_measure(config,table,contexts,predictions,selected)
        write_benchmark(config,table,contexts,predictions,selected)
    manifest(config)
    workload=json.loads((ROOT/'workloads/example.json').read_text(encoding='utf-8'))
    recommend(config,workload,apply=True)
    if physical:
        result=generate_report(config)
        save_json(ROOT/'artifacts/summary.json',result)
        print(json.dumps(result,indent=2),flush=True)
    return frame
