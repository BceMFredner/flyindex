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

def recommend(config,workload,apply=False):
    from stable_baselines3 import DQN
    import torch
    from .brain import FlyBrain
    from .database import connect,set_physical_mask
    torch.set_num_threads(2)
    seed=json.loads((ROOT/'artifacts/selected_seeds.json').read_text())['flywire']
    metadata=json.loads((ROOT/'artifacts/models'/f'flywire-{seed}.json').read_text())
    if metadata['config_fingerprint']!=config.fingerprint():
        raise ValueError('Configuration does not match trained model')
    context=parse_workload(workload)
    t=time.perf_counter()
    brain=FlyBrain(config)
    raw,activity=brain.encode(context)
    with np.load(ROOT/'artifacts/models/encoder-flywire.npz') as a:
        observation=np.clip((raw-a['mean'])/a['scale'],-10,10).astype(np.float32)
    with np.load(ROOT/'artifacts/models/projection-flywire.npz') as a:
        observation=np.clip(((observation-a['mean']) @ a['projection'])/a['scale'],-10,10).astype(np.float32)
    model=DQN.load(ROOT/'artifacts/models'/f'flywire-{seed}',device='cpu')
    action,_=model.predict(observation,deterministic=True)
    catalog=json.loads((ROOT/'artifacts/candidate_space.json').read_text())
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
    result={'applied':apply,'seed':int(seed),'action':int(action),'mask':mask,'workload':workload,'normalized_context':context.tolist(),'statements':ddls,'estimated_cost_before':before,'estimated_cost_after':after,'estimated_reward':expected_reward,'estimated_index_bytes':float(sizes[int(action)]),'actual_index_bytes':actual_bytes,'seconds_including_brain_loading':time.perf_counter()-t,'activity':activity,'config_fingerprint':config.fingerprint()}
    save_json(ROOT/'artifacts'/('deployment.json' if apply else 'recommendation.json'),result)
    sql='-- FlyIndex recommendation for the isolated experimental schema\n'+('\n'.join(d.replace('CREATE INDEX ','CREATE INDEX IF NOT EXISTS ',1)+';' for d in ddls) if ddls else '-- No secondary index recommended')+'\n'
    (ROOT/'artifacts/recommended_indexes.sql').write_text(sql,encoding='utf-8')
    print(json.dumps(result,ensure_ascii=False,indent=2),flush=True)
    return result
