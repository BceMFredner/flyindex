from __future__ import annotations
import json
import platform
import random
import sys
import time
import importlib.metadata
import numpy as np
import pandas as pd
from .config import ROOT, save_json
from .workload import CANDIDATES, QUERIES, make_contexts, rewards
from .database import connect, set_physical_mask, collect_costs, advisor_suggestions

def evaluate(config, table, contexts, features_by_variant, models, training):
    from .baselines import greedy_actions, supabase_actions
    masks=table['masks']; costs=table['costs']; sizes=table['sizes']
    reward_splits={k:rewards(x,costs,sizes,config) for k,x in contexts.items()}
    suggestions=advisor_suggestions(config)
    static=int(np.argmax(reward_splits['train'].mean(axis=0)))
    predictions={}; rows=[]
    for split in ('test','ood'):
        x=contexts[split]; r=reward_splits[split]; n=len(x)
        base=x[:,:len(QUERIES)] @ costs[0]
        predictions[split]={}
        methods=[('no_secondary',-1,np.zeros(n,dtype=int),0.0),('static_train_best',-1,np.full(n,static),0.0),('optimizer_oracle',-1,r.argmax(axis=1),0.0)]
        started=time.perf_counter()
        greedy=greedy_actions(r,masks,config.max_indexes)
        methods.append(('greedy',-1,greedy,(time.perf_counter()-started)*1000/n))
        started=time.perf_counter()
        adapter=supabase_actions(x,masks,suggestions)
        methods.append(('supabase_adapter',-1,adapter,(time.perf_counter()-started)*1000/n))
        for seed in config.seeds:
            actions=np.random.default_rng(seed+(999 if split=='ood' else 0)).integers(len(masks),size=n)
            methods.append(('random',seed,actions,0.0))
        for variant,seed_models in models.items():
            for seed,model in seed_models.items():
                started=time.perf_counter()
                actions,_=model.predict(features_by_variant[variant][split],deterministic=True)
                ms=(time.perf_counter()-started)*1000/n
                methods.append((variant,seed,actions,ms))
        for method,seed,actions,decision_ms in methods:
            predictions[split].setdefault(method,{})[str(seed)]=[int(a) for a in actions]
            for i,action in enumerate(actions):
                row_cost=float(x[i,:len(QUERIES)] @ costs[action])
                rows.append({'split':split,'method':method,'seed':seed,'context':i,'action':int(action),'mask':int(masks[action]),'reward':float(r[i,action]),'cost_ratio':row_cost/float(base[i]),'regret':float(r[i].max()-r[i,action]),'index_mb':float(sizes[action]/2**20),'head_inference_ms':decision_ms})
    frame=pd.DataFrame(rows)
    frame.to_csv(ROOT/'artifacts/evaluation.csv',index=False)
    save_json(ROOT/'artifacts/predictions.json',predictions)
    save_json(ROOT/'artifacts/training.json',training)
    # Seed selection for the physical experiment uses validation alone.
    selected={v:str(max(seeds,key=lambda s:next(t['best_validation_reward'] for t in training if t['variant']==v and t['seed']==s))) for v,seeds in models.items()}
    save_json(ROOT/'artifacts/selected_seeds.json',selected)
    return frame,predictions,selected

def physical_measure(config,table,contexts,predictions,selected):
    """Measure every distinct selected configuration, randomized across masks/queries.

    All measured workloads share templates and differ in frequency. Therefore
    timings are collected once per (mask, query, repeat), then reused in weighted
    workload sums. These sums are derived workload estimates, not complete traces.
    """
    masks=table['masks']
    methods=('no_secondary','random','static_train_best','greedy','supabase_adapter','dqn_mlp','flywire','shuffled','disconnected','optimizer_oracle')
    choices=[]
    for split in ('test','ood'):
        for method in methods:
            seed=selected.get(method,str(config.seeds[0]) if method=='random' else '-1')
            actions=predictions[split][method][seed]
            for i,action in enumerate(actions[:config.physical_contexts]):
                choices.append({'split':split,'context':i,'method':method,'seed':int(seed),'mask':int(masks[action])})
    required=sorted({r['mask'] for r in choices})
    rng=np.random.default_rng(8042)
    order=[int(m) for m in rng.permutation(required)]
    measurements=[]; builds=[]; plans={}
    with connect(config) as conn:
        set_physical_mask(conn,0)
        try:
            for position,mask in enumerate(order):
                set_physical_mask(conn,0)
                start=time.perf_counter()
                set_physical_mask(conn,mask)
                build=time.perf_counter()-start
                size=0
                for i,c in enumerate(CANDIDATES):
                    if mask&(1<<i):
                        size+=int(conn.execute('SELECT pg_relation_size(%s::regclass)',(c.name,)).fetchone()[0])
                if size>config.budget_mb*2**20:
                    raise RuntimeError(f'Actual index size exceeds budget for mask {mask}: {size}')
                builds.append({'mask':mask,'build_seconds':build,'actual_bytes':size})
                # One unrecorded warm-up for every query. No OS-cache flushing.
                for _,query in QUERIES:
                    conn.execute('EXPLAIN (ANALYZE, BUFFERS, TIMING OFF, FORMAT JSON) '+query).fetchone()
                for repeat in range(config.physical_repeats):
                    for qi in rng.permutation(len(QUERIES)):
                        name,query=QUERIES[qi]
                        start=time.perf_counter()
                        plan=conn.execute('EXPLAIN (ANALYZE, BUFFERS, TIMING OFF, FORMAT JSON) '+query).fetchone()[0][0]
                        wall=(time.perf_counter()-start)*1000
                        measurements.append({'mask':mask,'query':int(qi),'repeat':repeat,'execution_ms':float(plan['Execution Time']),'planning_ms':float(plan['Planning Time']),'wall_ms':wall,'shared_hit_blocks':int(plan['Plan'].get('Shared Hit Blocks',0)),'shared_read_blocks':int(plan['Plan'].get('Shared Read Blocks',0))})
                        if repeat==0:
                            plans[f'{mask}:{name}']=plan
                print(f'Physical configuration {position+1}/{len(order)}: mask={mask}, size={size/2**20:.2f} MiB, build={build:.2f}s',flush=True)
        finally:
            set_physical_mask(conn,0)
    pd.DataFrame(measurements).to_csv(ROOT/'artifacts/physical_queries.csv',index=False)
    pd.DataFrame(builds).to_csv(ROOT/'artifacts/index_builds.csv',index=False)
    save_json(ROOT/'artifacts/physical_plans.json',plans)
    timing=pd.DataFrame(measurements).groupby(['mask','query']).execution_ms.median()
    out=[]
    for row in choices:
        x=contexts[row['split']][row['context'],:len(QUERIES)]
        ms=float(sum(x[q]*timing.loc[(row['mask'],q)] for q in range(len(QUERIES))))
        base=float(sum(x[q]*timing.loc[(0,q)] for q in range(len(QUERIES))))
        info=next(b for b in builds if b['mask']==row['mask'])
        out.append({**row,'weighted_query_ms':ms,'baseline_ms':base,'speedup':base/max(ms,1e-12),'build_seconds':info['build_seconds'],'actual_index_mb':info['actual_bytes']/2**20})
    physical=pd.DataFrame(out)
    physical.to_csv(ROOT/'artifacts/physical_workloads.csv',index=False)
    return physical

def write_benchmark(config,table,contexts,predictions,selected):
    """Real SQL insert/update batches, all rolled back; no data distribution drift."""
    masks={0}
    for split in ('test','ood'):
        for method in ('flywire','dqn_mlp','greedy','supabase_adapter'):
            seed=selected.get(method,'-1')
            for action in predictions[split][method][seed][:config.physical_contexts]:
                masks.add(int(table['masks'][action]))
    rows=[]
    with connect(config) as conn:
        try:
            for mask in np.random.default_rng(342).permutation(sorted(masks)):
                set_physical_mask(conn,0)
                set_physical_mask(conn,int(mask))
                for repeat in range(config.physical_repeats+1):
                    t=time.perf_counter()
                    with conn.transaction(force_rollback=True):
                        conn.execute("INSERT INTO orders SELECT %s+i,42,1094,1,99.0,repeat('x',64) FROM generate_series(1,500) i",(config.rows,))
                        conn.execute('INSERT INTO items SELECT %s+i,%s+i,123,2 FROM generate_series(1,500) i',(config.rows*3,config.rows))
                        conn.execute('UPDATE orders SET status=(status+1)%%5, total=total+1 WHERE id BETWEEN %s AND %s',(config.rows//2,config.rows//2+499))
                    elapsed=(time.perf_counter()-t)*1000
                    if repeat:
                        rows.append({'mask':int(mask),'repeat':repeat-1,'batch_ms':elapsed,'inserted_orders':500,'inserted_items':500,'updated_orders':500})
                # Reclaim aborted tuples between configurations to prevent later
                # write batches from inheriting all prior configurations' bloat.
                for name in ('orders','items'):
                    conn.execute(f'VACUUM {name}')
        finally:
            set_physical_mask(conn,0)
            for name in ('orders','items'):
                conn.execute(f'VACUUM {name}')
    pd.DataFrame(rows).to_csv(ROOT/'artifacts/write_batches.csv',index=False)
    return rows

def manifest(config):
    import psutil
    from datetime import datetime
    from zoneinfo import ZoneInfo
    import shutil
    packages={p:importlib.metadata.version(p) for p in ('numpy','scipy','pandas','pyarrow','psycopg','torch','stable-baselines3','gymnasium')}
    info={'time':datetime.now(ZoneInfo('Asia/Yekaterinburg')).isoformat(),'config':config.dump(),'config_fingerprint':config.fingerprint(),'python':sys.version,'platform':platform.platform(),'cpu_count':psutil.cpu_count(),'ram_bytes':psutil.virtual_memory().total,'packages':packages,'sources':json.loads((ROOT/'data/connectome/source.json').read_text()),'disk_free_bytes':{str(ROOT.anchor):shutil.disk_usage(ROOT).free},'database_runtime':json.loads((ROOT/'.runtime/sources.json').read_text())}
    save_json(ROOT/'artifacts/manifest.json',info)
    return info
