"""Reproducible research V2 command. Original artifacts and database are preserved."""
from __future__ import annotations
from datetime import datetime
from zoneinfo import ZoneInfo
import json
import numpy as np
import pandas as pd
from stable_baselines3 import DQN
from .config import Config,ROOT,directories,save_json
from .database import start
from .research_workload import StudyConfig,OUT,banks,contexts,reward_matrix
from .research_learning import VARIANTS,features,train_models

def _protocol(config,bank_list,records):
    OUT.mkdir(exist_ok=True)
    path=OUT/'protocol.json'
    if path.exists():
        existing=json.loads(path.read_text(encoding='utf-8'))
        if existing['config_fingerprint']!=config.fingerprint():
            raise ValueError('Research output belongs to a different frozen protocol')
    else:
        save_json(path,{'frozen_at':datetime.now(ZoneInfo('Asia/Yekaterinburg')).isoformat(),'config':config.dump(),'config_fingerprint':config.fingerprint(),'primary_comparisons':['flywire_hybrid8 versus flywire','flywire_hybrid8 versus dqn_mlp_hybrid8'],'fixed_k':config.hybrid_k,'test_metrics_inspected':False,'not_external_preregistration':True})
    bank_path=OUT/'banks.json'
    if bank_path.exists() and json.loads(bank_path.read_text(encoding='utf-8'))!=bank_list:
        raise ValueError('SQL bank definitions changed: use a new version/output directory')
    save_json(bank_path,bank_list)
    save_json(OUT/'contexts.json',records)
    if not (OUT/'analysis_plan.json').exists():
        save_json(OUT/'analysis_plan.json',{'primary_k':8,'secondary_k':[4,16],'primary_comparisons':[['flywire_hybrid8','flywire'],['flywire_hybrid8','dqn_mlp_hybrid8']],'anatomy_controls':['shuffled','disconnected'],'mechanism_control':'random_hybrid8','statistics':'paired seed/parameter-bank bootstrap, fixed-scale strata','sticky_switch_penalty':.02,'not_external_preregistration':True})

def _table():
    with np.load(OUT/'planner_tables.npz') as saved:
        return {k:saved[k] for k in saved.files}

def _models(config):
    if not (OUT/'training.json').exists():
        raise RuntimeError('Run research train first; final training metadata is missing')
    return {v:{s:DQN.load(OUT/'models'/f'{v}-{s}',device='cpu') for s in config.seeds} for v in VARIANTS}

def run(stage='run'):
    config=StudyConfig();directories();OUT.mkdir(exist_ok=True)
    bank_list=banks(config);x,records=contexts(config,bank_list)
    _protocol(config,bank_list,records)
    if stage in ('run','prepare'):
        from .research_database import prepare_dataset,collect_tables,supabase_suggestions
        from .research_baselines import ensure_hyrise
        start(Config())
        ensure_hyrise()
        for scale in config.scales:
            prepare_dataset(scale)
        table=collect_tables(config,bank_list)
        supabase_suggestions(config,bank_list)
        if stage=='prepare':
            return
    else:
        table=None
    if stage=='encode':
        for variant in VARIANTS[1:]:
            features(config,x,variant)
        return
    if stage in ('run','train'):
        table=table if table is not None else _table()
        representations,models,rewards=train_models(config,x,records,table)
        if stage=='train':
            return
    elif stage in ('evaluate','measure','dynamic'):
        table=_table();models=_models(config)
        rewards=reward_matrix(config,records,table['costs'],table['sizes'])
        if stage=='evaluate':
            representations={v:features(config,x,v) for v in VARIANTS}
    if stage in ('run','evaluate'):
        from .research_evaluation import evaluate
        suggestions=json.loads((OUT/'supabase.json').read_text(encoding='utf-8'))
        evaluation,selected=evaluate(config,records,table,representations,models,rewards,suggestions)
        if stage=='evaluate':
            return
    elif stage in ('measure','dynamic'):
        evaluation=pd.read_csv(OUT/'evaluation.csv')
        selected={k:int(v) for k,v in json.loads((OUT/'selected_seeds.json').read_text()).items()}
    if stage in ('run','measure'):
        from .research_measurement import physical_measure
        physical_measure(config,bank_list,records,evaluation,selected)
        if stage=='measure':
            return
    if stage in ('run','dynamic'):
        from .research_measurement import dynamic_traces
        dynamic_traces(config,bank_list,records,table,models,selected)
        if stage=='dynamic':
            return
    if stage in ('run','report'):
        from .research_reporting import solver_benchmark,export_data,manifest,generate_report,package_artifacts
        if table is None:
            table=_table()
        solver_benchmark(x)
        export_data(config,bank_list,records,table)
        manifest(config)
        results=generate_report(config)
        archive=package_artifacts()
        print(json.dumps({'results':results,'archive':archive},ensure_ascii=False,indent=2),flush=True)

if __name__=='__main__':
    import sys
    run(sys.argv[1] if len(sys.argv)>1 else 'run')
