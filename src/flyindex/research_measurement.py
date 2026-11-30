from __future__ import annotations
import json
import time
import numpy as np
import pandas as pd
from .config import Config,save_json
from .brain import FlyBrain
from .research_workload import OUT,INDEXES
from .research_database import study_connect,set_indexes,Planner
from .research_learning import apply_encoder,q_values,shortlist
from .research_baselines import greedy

def physical_measure(config,bank_list,records,evaluation,selected_seeds):
    query_path=OUT/'physical_queries.csv';result_path=OUT/'physical_workloads.csv'
    if query_path.exists() and result_path.exists():
        return pd.read_csv(result_path)
    methods=('no_secondary','greedy','supabase_adapter','hyrise_drop_adapter','dqn_mlp','dqn_mlp_hybrid8','flywire','flywire_hybrid8','shuffled','disconnected','random_hybrid8')
    choices=[]
    for split in ('test','ood'):
        for scale in config.scales:
            context_ids=[r['context'] for r in records if r['split']==split and r['scale']==scale][:config.physical_per_split_scale]
            for method in methods:
                stem=method.split('_hybrid')[0]
                seed=selected_seeds.get(stem,config.seeds[0] if method.startswith('random') else -1)
                selected=evaluation[(evaluation['split']==split)&(evaluation.scale==scale)&(evaluation.context.isin(context_ids))&(evaluation.method==method)&(evaluation.seed==seed)]
                if len(selected)!=len(context_ids):
                    raise ValueError(f'Missing physical choices for {method}/{split}/{scale}')
                choices.extend(selected[['split','scale','bank_index','context','method','seed','mask']].to_dict('records'))
    required=sorted({(float(r['scale']),int(r['bank_index']),int(r['mask'])) for r in choices})
    rng=np.random.default_rng(8063)
    required=[required[int(i)] for i in rng.permutation(len(required))]
    measurements=[];builds=[];plans={}
    for scale in config.scales:
        with study_connect(scale) as conn:
            set_indexes(conn,0)
            try:
                selected=[r for r in required if r[0]==scale]
                for position,(_,bi,mask) in enumerate(selected):
                    set_indexes(conn,0)
                    tick=time.perf_counter();set_indexes(conn,mask);build=time.perf_counter()-tick
                    size=sum(int(conn.execute('SELECT pg_relation_size(%s::regclass)',(idx.name,)).fetchone()[0]) for i,idx in enumerate(INDEXES) if mask&(1<<i))
                    if size>config.budget_bytes(scale):
                        raise RuntimeError(f'Actual storage budget exceeded: SF={scale}, mask={mask}')
                    builds.append({'scale':scale,'bank_index':bi,'mask':mask,'build_seconds':build,'actual_index_bytes':size})
                    queries=bank_list[bi]['queries']
                    for query in queries:
                        conn.execute('EXPLAIN (ANALYZE, BUFFERS, TIMING OFF, FORMAT JSON) '+query).fetchone()
                    for repeat in range(config.physical_repeats):
                        for qi in rng.permutation(len(queries)):
                            tick=time.perf_counter()
                            plan=conn.execute('EXPLAIN (ANALYZE, BUFFERS, TIMING OFF, FORMAT JSON) '+queries[qi]).fetchone()[0][0]
                            wall=time.perf_counter()-tick
                            measurements.append({'scale':scale,'bank_index':bi,'mask':mask,'query_index':int(qi),'repeat':repeat,'execution_ms':float(plan['Execution Time']),'planning_ms':float(plan['Planning Time']),'wall_ms':wall*1000,'shared_hit_blocks':int(plan['Plan'].get('Shared Hit Blocks',0)),'shared_read_blocks':int(plan['Plan'].get('Shared Read Blocks',0))})
                            if repeat==0:
                                plans[f'{scale}:{bi}:{mask}:{qi}']=plan
                    print(f'TPC-H physical SF={scale}: {position+1}/{len(selected)}, bank={bi}, mask={mask}, build={build:.3f}s',flush=True)
                    # Progress files preserve completed measurements after interruptions.
                    pd.DataFrame(measurements).to_csv(OUT/'physical_queries.partial.csv',index=False)
            finally:
                set_indexes(conn,0)
    frame=pd.DataFrame(measurements)
    frame.to_csv(query_path,index=False)
    pd.DataFrame(builds).to_csv(OUT/'physical_builds.csv',index=False)
    save_json(OUT/'physical_plans.json',plans)
    times=frame.groupby(['scale','bank_index','mask','query_index']).execution_ms.median()
    by_context={(r['split'],r['context']):r for r in records}
    rows=[]
    for choice in choices:
        r=by_context[(choice['split'],choice['context'])];w=r['weights']
        key=(choice['scale'],choice['bank_index'],choice['mask'])
        latency=sum(w[qi]*times.loc[(*key,qi)] for qi in range(8))
        base=sum(w[qi]*times.loc[(choice['scale'],choice['bank_index'],0,qi)] for qi in range(8))
        build=next(b for b in builds if (b['scale'],b['bank_index'],b['mask'])==key)
        rows.append({**choice,'weighted_execution_ms':float(latency),'baseline_ms':float(base),'speedup':float(base/max(latency,1e-12)),**{k:build[k] for k in ('build_seconds','actual_index_bytes')}})
    result=pd.DataFrame(rows);result.to_csv(result_path,index=False)
    return result

def _live_reward(config,record,planner,mask,index_sizes):
    weights=np.asarray(record['weights'])
    base=float(planner.costs(0)@weights)
    size=float(np.asarray(index_sizes)@np.array([(int(mask)>>i)&1 for i in range(len(INDEXES))]))
    return 1-float(planner.costs(mask)@weights)/base-(config.storage_penalty+config.write_penalty*record['write_fraction'])*size/config.budget_bytes(record['scale'])

def dynamic_traces(config,bank_list,records,table,models,selected_seeds):
    """Real sequential SQL traces including live neural and optimizer overhead.

    Each window observes its workload before choosing indexes; no future windows
    are exposed. Read-only data, changing query mixes. Hysteresis is a fixed
    engineering heuristic, not a biologically validated learning rule.
    """
    path=OUT/'dynamic_windows.csv'
    if path.exists():
        return pd.read_csv(path)
    by_key={(r['split'],r['context']):r for r in records}
    encoders={}
    with np.load(OUT/'models/encoder-flywire.npz') as saved:
        encoders['flywire']={k:saved[k] for k in saved.files}
    brain=FlyBrain(Config(),'flywire',propagation='event')
    methods=('no_secondary','greedy','dqn_mlp_hybrid8','flywire','flywire_hybrid8','flywire_hybrid8_sticky')
    output=[];query_rows=[];order_rng=np.random.default_rng(2601129)
    masks=table['masks'];mask_lookup={int(m):i for i,m in enumerate(masks)}
    # Fixed chronological scenarios, each with alternating test and OOD phases.
    for scale_index,scale in enumerate(config.scales):
        for trace_id in range(2):
            scenario=[]
            for window in range(config.trace_windows):
                split='test' if window<config.trace_windows//2 else 'ood'
                candidates=[r for r in records if r['split']==split and r['scale']==scale]
                record=candidates[(window*7+trace_id*11)%len(candidates)]
                rng=np.random.default_rng(70000+trace_id*100+window)
                query_ids=rng.choice(8,size=config.trace_queries_per_window,p=np.asarray(record['weights'])/np.sum(record['weights'])).tolist()
                scenario.append((record,query_ids))
            for method in order_rng.permutation(methods):
                with study_connect(scale) as execution,study_connect(scale) as planning:
                    set_indexes(execution,0)
                    current_mask=0
                    # Uniform no-index warm-up outside timed windows, identical queries.
                    for record,_ in scenario:
                        for query in bank_list[record['bank_index']]['queries']:
                            execution.execute('EXPLAIN (ANALYZE, TIMING OFF, FORMAT JSON) '+query).fetchone()
                    try:
                        for window,(record,query_ids) in enumerate(scenario):
                            window_start=time.perf_counter();decision_start=window_start
                            planner=Planner(planning,bank_list[record['bank_index']]['queries']);planner.hide_physical()
                            context=np.array([*record['weights'],*bank_list[record['bank_index']]['descriptors'],scale/max(config.scales),record['write_fraction']],np.float32)
                            encoding_seconds=0.;candidate_actions=[]
                            if method=='no_secondary':
                                action=0
                            elif method=='greedy':
                                current_action=0
                                current_value=_live_reward(config,record,planner,0,table['index_sizes'][scale_index])
                                while True:
                                    candidates=[mask_lookup[int(masks[current_action])|(1<<i)] for i in range(len(INDEXES)) if not int(masks[current_action])&(1<<i) and int(masks[current_action])|(1<<i) in mask_lookup]
                                    if not candidates:
                                        break
                                    values=[_live_reward(config,record,planner,masks[a],table['index_sizes'][scale_index]) for a in candidates]
                                    winner=int(np.argmax(values))
                                    if values[winner]<=current_value+1e-9:
                                        break
                                    current_action=candidates[winner];current_value=values[winner]
                                action=current_action
                            else:
                                variant='dqn_mlp' if method.startswith('dqn') else 'flywire'
                                if variant=='flywire':
                                    tick=time.perf_counter();raw,_=brain.encode(context)
                                    observation=apply_encoder(raw,encoders['flywire']);encoding_seconds=time.perf_counter()-tick
                                else:
                                    observation=context
                                scores=q_values(models[variant][selected_seeds[variant]],observation[None,:])[0]
                                if method=='flywire':
                                    action=int(np.argmax(scores))
                                else:
                                    incumbent=mask_lookup[current_mask] if method.endswith('_sticky') else None
                                    candidate_actions=shortlist(scores,config.hybrid_k,incumbent)
                                    values=np.array([_live_reward(config,record,planner,masks[a],table['index_sizes'][scale_index]) for a in candidate_actions])
                                    if method.endswith('_sticky'):
                                        # Fixed 0.02 normalized reward switching surcharge,
                                        # selected before evaluation, unrelated to future queries.
                                        values-=np.array([0 if int(masks[a])==current_mask else .02 for a in candidate_actions])
                                    action=int(candidate_actions[int(np.argmax(values))])
                            chosen_mask=int(masks[action]);decision_seconds=time.perf_counter()-decision_start
                            calls=planner.explain_calls;planner.close()
                            tick=time.perf_counter();set_indexes(execution,chosen_mask);ddl_seconds=time.perf_counter()-tick
                            actual_bytes=sum(int(execution.execute('SELECT pg_relation_size(%s::regclass)',(idx.name,)).fetchone()[0]) for i,idx in enumerate(INDEXES) if chosen_mask&(1<<i))
                            if actual_bytes>config.budget_bytes(scale):
                                raise RuntimeError('Dynamic trace storage budget exceeded')
                            workload_start=time.perf_counter();server_ms=0.
                            for step,qi in enumerate(query_ids):
                                tick=time.perf_counter()
                                plan=execution.execute('EXPLAIN (ANALYZE, BUFFERS, TIMING OFF, FORMAT JSON) '+bank_list[record['bank_index']]['queries'][qi]).fetchone()[0][0]
                                wall=time.perf_counter()-tick;server_ms+=float(plan['Execution Time'])
                                query_rows.append({'scale':scale,'trace_id':trace_id,'method':str(method),'window':window,'position':step,'query_index':qi,'mask':chosen_mask,'execution_ms':float(plan['Execution Time']),'wall_seconds':wall})
                            workload_seconds=time.perf_counter()-workload_start
                            output.append({'scale':scale,'trace_id':trace_id,'method':str(method),'window':window,'split':record['split'],'context':record['context'],'bank_index':record['bank_index'],'previous_mask':current_mask,'mask':chosen_mask,'changed':int(chosen_mask!=current_mask),'added_indexes':int((chosen_mask&~current_mask).bit_count()),'removed_indexes':int((current_mask&~chosen_mask).bit_count()),'actual_index_bytes':actual_bytes,'queries':len(query_ids),'decision_seconds':decision_seconds,'encoding_seconds':encoding_seconds,'ddl_seconds':ddl_seconds,'workload_wall_seconds':workload_seconds,'server_execution_seconds':server_ms/1000,'total_wall_seconds':time.perf_counter()-window_start,'planner_explain_calls':calls})
                            current_mask=chosen_mask
                    finally:
                        set_indexes(execution,0)
                print(f'Dynamic SF={scale}, trace={trace_id}, method={method} complete',flush=True)
                pd.DataFrame(output).to_csv(OUT/'dynamic_windows.partial.csv',index=False)
    frame=pd.DataFrame(output);frame.to_csv(path,index=False)
    pd.DataFrame(query_rows).to_csv(OUT/'dynamic_queries.csv',index=False)
    save_json(OUT/'dynamic_protocol.json',{'windows':config.trace_windows,'queries_per_window':config.trace_queries_per_window,'traces_per_scale':2,'method_order_seed':2601129,'query_sampling_seed_formula':'70000 + trace_id*100 + window','setup_and_warmup':'outside measured windows; same no-index warmup for all methods','full_neural_encoding':'executed and timed live; no cached features in online traces','sticky_switch_penalty':.02,'learning':'offline trained policy, no online weight updates','writes':'not executed in this trace experiment; offline reward uses a heuristic write penalty','inference':'current-window mix is observed before execution; future mixes hidden'})
    return frame
