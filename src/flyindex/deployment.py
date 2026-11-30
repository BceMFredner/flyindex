from __future__ import annotations
import json
import time
import numpy as np
from .config import ROOT, save_json
from .workload import CANDIDATES, QUERIES, rewards

def parse_workload(value):
    frequencies=value.get('frequencies',{})
    names=[q[0] for q in QUERIES]
    unknown=set(frequencies)-set(names)
    if unknown:
        raise ValueError(f'Unknown query templates: {sorted(unknown)}')
    vector=np.asarray([frequencies.get(n,0) for n in names],dtype=np.float64)
    write=float(value.get('write_fraction',0))
    if not np.all(np.isfinite(vector)) or np.any(vector<0) or vector.sum()<=0:
        raise ValueError('Frequencies must be finite, nonnegative, with positive sum')
    if not np.isfinite(write) or not 0<=write<=1:
        raise ValueError('write_fraction must be between 0 and 1')
    return np.append(vector/vector.sum(),write).astype(np.float32)

def verify_ranked_proposals(config,context,catalog,scores,k):
    """Validate a bounded shortlist against the live planner, preserving real indexes."""
    from .database import connect
    if k<2:
        raise ValueError('Verification needs at least two slots, including the no-index guard')
    actions=[0]
    for action in np.argsort(-np.asarray(scores),kind='stable'):
        if int(action) not in actions:
            actions.append(int(action))
        if len(actions)>=min(k,len(scores)):
            break
    measurements=[];calls=0
    with connect(config) as conn:
        try:
            conn.execute('SELECT hypopg_unhide_all_indexes()')
            for candidate in CANDIDATES:
                oid=conn.execute('SELECT to_regclass(%s)::oid',(candidate.name,)).fetchone()[0]
                if oid:
                    conn.execute('SELECT hypopg_hide_index(%s)',(oid,))
            for action in actions:
                conn.execute('SELECT hypopg_reset()')
                mask=int(catalog['masks'][action]);size=0
                for i,candidate in enumerate(CANDIDATES):
                    if mask&(1<<i):
                        oid=conn.execute('SELECT indexrelid FROM hypopg_create_index(%s)',(candidate.ddl,)).fetchone()[0]
                        size+=int(conn.execute('SELECT hypopg_relation_size(%s)',(oid,)).fetchone()[0])
                if size>config.budget_mb*2**20:
                    continue
                row=[]
                for _,query in QUERIES:
                    row.append(float(conn.execute('EXPLAIN (FORMAT JSON) '+query).fetchone()[0][0]['Plan']['Total Cost']))
                    calls+=1
                measurements.append({'action':action,'mask':mask,'size':size,'costs':row})
        finally:
            conn.execute('SELECT hypopg_reset()')
            conn.execute('SELECT hypopg_unhide_all_indexes()')
    costs=np.asarray([r['costs'] for r in measurements]);sizes=np.asarray([r['size'] for r in measurements])
    values=rewards(context[None,:],costs,sizes,config)[0]
    winner=int(np.argmax(values));selected=measurements[winner]
    return {'action':selected['action'],'expected_reward':float(values[winner]),'cost_before':float(context[:len(QUERIES)]@costs[0]),'cost_after':float(context[:len(QUERIES)]@costs[winner]),'estimated_index_bytes':selected['size'],'verified_configurations':len(measurements),'planner_explain_calls':calls,'evaluated_actions':[r['action'] for r in measurements]}

def recommend(config,workload,apply=False,propagation='event',verify_topk=0):
    from stable_baselines3 import DQN
    import torch
    from .brain import FlyBrain
    from .database import connect,set_physical_mask
    torch.set_num_threads(2)
    if verify_topk not in (0,) and verify_topk<2:
        raise ValueError('verify_topk must be zero or at least two')
    seed=json.loads((ROOT/'artifacts/selected_seeds.json').read_text())['flywire']
    metadata=json.loads((ROOT/'artifacts/models'/f'flywire-{seed}.json').read_text())
    if metadata['config_fingerprint']!=config.fingerprint():
        raise ValueError('Configuration does not match trained model')
    context=parse_workload(workload)
    t=time.perf_counter()
    brain=FlyBrain(config,propagation=propagation)
    raw,activity=brain.encode(context)
    with np.load(ROOT/'artifacts/models/encoder-flywire.npz') as a:
        observation=np.clip((raw-a['mean'])/a['scale'],-10,10).astype(np.float32)
    with np.load(ROOT/'artifacts/models/projection-flywire.npz') as a:
        observation=np.clip(((observation-a['mean']) @ a['projection'])/a['scale'],-10,10).astype(np.float32)
    model=DQN.load(ROOT/'artifacts/models'/f'flywire-{seed}',device='cpu')
    action,_=model.predict(observation,deterministic=True)
    proposal=int(action)
    catalog=json.loads((ROOT/'artifacts/candidate_space.json').read_text())
    verification=None
    if verify_topk:
        with torch.inference_mode():
            scores=model.q_net(torch.as_tensor(observation[None,:],dtype=torch.float32,device=model.device)).cpu().numpy()[0]
        verification=verify_ranked_proposals(config,context,catalog,scores,verify_topk)
        action=verification['action']
    mask=int(catalog['masks'][int(action)])
    ddls=[c.ddl for i,c in enumerate(CANDIDATES) if mask&(1<<i)]
    actual_bytes=None
    if apply:
        with connect(config) as conn, conn.transaction():
            set_physical_mask(conn,mask)
            actual_bytes=sum(int(conn.execute('SELECT pg_relation_size(%s::regclass)',(c.name,)).fetchone()[0]) for i,c in enumerate(CANDIDATES) if mask&(1<<i))
            if actual_bytes>config.budget_mb*2**20:
                raise ValueError('Physical index size exceeds budget; transaction rolled back')
    costs=np.asarray(catalog['costs']);sizes=np.asarray(catalog['sizes_bytes'])
    expected_reward=float(rewards(context[None,:],costs,sizes,config)[0,int(action)])
    before=float(context[:len(QUERIES)] @ costs[0]);after=float(context[:len(QUERIES)] @ costs[int(action)])
    estimated_size=float(sizes[int(action)])
    if verification:
        before=verification['cost_before'];after=verification['cost_after'];expected_reward=verification['expected_reward'];estimated_size=verification['estimated_index_bytes']
    result={'applied':apply,'seed':int(seed),'proposal_action':proposal,'action':int(action),'mask':mask,'workload':workload,'normalized_context':context.tolist(),'statements':ddls,'estimated_cost_before':before,'estimated_cost_after':after,'estimated_reward':expected_reward,'estimated_index_bytes':estimated_size,'actual_index_bytes':actual_bytes,'seconds_including_brain_loading':time.perf_counter()-t,'activity':activity,'config_fingerprint':config.fingerprint(),'propagation':propagation,'verification':verification,'cost_source':'live_hypopg' if verification else 'cached_planner_table'}
    save_json(ROOT/'artifacts'/('deployment.json' if apply else 'recommendation.json'),result)
    sql='-- FlyIndex recommendation for the isolated experimental schema\n'+('\n'.join(d.replace('CREATE INDEX ','CREATE INDEX IF NOT EXISTS ',1)+';' for d in ddls) if ddls else '-- No secondary index recommended')+'\n'
    (ROOT/'artifacts/recommended_indexes.sql').write_text(sql,encoding='utf-8')
    print(json.dumps(result,ensure_ascii=False,indent=2),flush=True)
    return result
