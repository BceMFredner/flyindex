from __future__ import annotations
import json
import time
import numpy as np
import pandas as pd
from .config import save_json
from .research_workload import OUT,INDEXES
from .research_learning import VARIANTS,q_values,shortlist
from .research_baselines import greedy,supabase,hyrise_drop

def evaluate(config,records,table,representations,models,reward_splits,suggestions):
    masks=table['masks'];lookup={int(m):i for i,m in enumerate(masks)}
    rows=[];rankings={};training=json.loads((OUT/'training.json').read_text())
    selected_seeds={v:max(config.seeds,key=lambda s:next(r['best_validation_reward'] for r in training if r['variant']==v and r['seed']==s)) for v in VARIANTS}
    save_json(OUT/'selected_seeds.json',selected_seeds)
    upstream=hyrise_drop(config,records)
    drop_lookup={(r['split'],r['context']):r for r in upstream}
    static=int(np.argmax(reward_splits['train'].mean(0)))
    for split in ('test','ood'):
        split_records=[r for r in records if r['split']==split]
        score_map={};inference={}
        for variant in VARIANTS:
            for seed in config.seeds:
                start=time.perf_counter()
                scores=q_values(models[variant][seed],representations[variant][split])
                score_map[(variant,seed)]=scores
                inference[(variant,seed)]=(time.perf_counter()-start)*1000/len(scores)
                rankings[f'{split}:{variant}:{seed}']=np.argsort(-scores,axis=1,kind='stable')[:,:16].tolist()
        for record in split_records:
            ci=record['context'];si=record['scale_index'];bi=record['bank_index']
            reward=reward_splits[split][ci]
            weights=np.asarray(record['weights'])
            costs=table['costs'][si,bi]@weights
            base=float(costs[0])
            selections=[('no_secondary',-1,0,0,0.),('static_train_best',-1,static,0,0.),('optimizer_oracle',-1,int(reward.argmax()),len(masks),0.)]
            ga,checks=greedy(reward,masks)
            selections.append(('greedy',-1,ga,checks,0.))
            selections.append(('supabase_adapter',-1,supabase(record,masks,suggestions),2,0.))
            drop=drop_lookup[(split,ci)]
            selections.append(('hyrise_drop_adapter',-1,lookup[drop['mask']],drop['configuration_requests'],drop['seconds']*1000))
            for seed in config.seeds:
                rng=np.random.default_rng(seed+ci*7919+(0 if split=='test' else 1000003))
                random_scores=rng.normal(size=len(masks))
                selections.append(('random',seed,int(np.argmax(random_scores)),0,0.))
                candidate=shortlist(random_scores,config.hybrid_k)
                chosen=int(candidate[np.argmax(reward[candidate])])
                selections.append(('random_hybrid8',seed,chosen,len(candidate),0.))
                for variant in VARIANTS:
                    scores=score_map[(variant,seed)][ci]
                    selections.append((variant,seed,int(np.argmax(scores)),0,inference[(variant,seed)]))
                    ks=(4,8,16) if variant in ('flywire','dqn_mlp') else (8,)
                    for k in ks:
                        candidate=shortlist(scores,k)
                        chosen=int(candidate[np.argmax(reward[candidate])])
                        selections.append((variant+f'_hybrid{k}',seed,chosen,len(candidate),inference[(variant,seed)]))
            for method,seed,action,checks,head_ms in selections:
                rows.append({'split':split,'context':ci,'scale':record['scale'],'scale_index':si,'bank_id':record['bank_id'],'bank_index':bi,'method':method,'seed':seed,'action':int(action),'mask':int(masks[action]),'cost_ratio':float(costs[action]/base),'reward':float(reward[action]),'regret':float(reward.max()-reward[action]),'estimated_index_mb':float(table['sizes'][si,action]/2**20),'configuration_checks_modelled':checks,'explain_calls_modelled':checks*8,'head_inference_ms':head_ms})
    frame=pd.DataFrame(rows)
    frame.to_csv(OUT/'evaluation.csv',index=False)
    save_json(OUT/'rankings.json',rankings)
    return frame,selected_seeds

def paired_interval(frame,method,reference,metric='reward',draws=2000):
    """Paired crossed bootstrap of seeds and SQL parameter banks.

    Scales are fixed strata, not claimed independent random database samples.
    Contexts within a parameter bank are averaged before resampling to avoid
    treating shared SQL cost measurements as independent database experiments.
    """
    keys=['split','scale','bank_id','context','seed']
    left=frame[frame.method==method][keys+[metric]]
    right=frame[frame.method==reference][keys+[metric]]
    if set(left.seed.unique())=={-1} and set(right.seed.unique())!={-1}:
        left=left.drop(columns='seed').merge(right[['seed']].drop_duplicates(),how='cross')
    if set(right.seed.unique())=={-1} and set(left.seed.unique())!={-1}:
        right=right.drop(columns='seed').merge(left[['seed']].drop_duplicates(),how='cross')
    joined=left.merge(right,on=keys,suffixes=('_method','_reference'),validate='one_to_one')
    if len(joined)!=len(left) or len(joined)!=len(right):
        raise ValueError('Unpaired observations in statistical comparison')
    joined['difference']=joined[metric+'_method']-joined[metric+'_reference']
    grouped=joined.groupby(['scale','bank_id','seed']).difference.mean().reset_index()
    seeds=sorted(grouped.seed.unique())
    bank_ids=sorted(grouped.bank_id.unique())
    strata={scale:g.pivot(index='seed',columns='bank_id',values='difference').reindex(index=seeds,columns=bank_ids).to_numpy() for scale,g in grouped.groupby('scale')}
    if any(np.isnan(matrix).any() for matrix in strata.values()):
        raise ValueError('The crossed design requires the same banks and seeds at each scale')
    rng=np.random.default_rng(2601129);samples=[]
    for _ in range(draws):
        seed_ids=rng.integers(len(seeds),size=len(seeds))
        # The same SQL parameter bank is repeated at both scales. Resample that
        # bank jointly across scales to preserve this repeated-measure structure.
        sampled_banks=rng.integers(len(bank_ids),size=len(bank_ids))
        values=[]
        for matrix in strata.values():
            values.append(matrix[seed_ids[:,None],sampled_banks[None,:]].mean())
        samples.append(float(np.mean(values)))
    low,high=np.quantile(samples,[.025,.975])
    return {'method':method,'reference':reference,'metric':metric,'mean_difference':float(grouped.difference.mean()),'ci95_low':float(low),'ci95_high':float(high),'bootstrap_draws':draws,'paired_rows':len(joined),'seed_count':len(seeds),'parameter_banks_per_scale':{str(k):int(v.shape[1]) for k,v in strata.items()},'bank_resampling':'joint across scales, preserving repeated SQL parameters','interpretation':'conditional on fixed TPC-H databases, input mapping and parameter banks; intervals are not general-purpose superiority tests'}
