from __future__ import annotations
import json
import logging
import sys
import time
import hashlib
import io
import zipfile
import numpy as np
from .config import ROOT,save_json
from .research_workload import OUT,INDEXES,bits
from .research_database import Planner,study_connect

def ensure_hyrise():
    """Install the small pinned MIT source dependency in the project data folder."""
    destination=ROOT/'data/vendor/hyrise'
    if (destination/'source.json').exists():
        source=json.loads((destination/'source.json').read_text())
        for record in source['files']:
            if hashlib.sha256((destination/record['file']).read_bytes()).hexdigest()!=record['sha256']:
                raise RuntimeError('Hyrise source checksum mismatch: '+record['file'])
        return destination
    import requests
    commit='61f08074d1505ee14bfccee772ff1a539d7910b4'
    url=f'https://codeload.github.com/hyrise/index_selection_evaluation/zip/{commit}'
    response=requests.get(url,timeout=(15,90));response.raise_for_status()
    digest=hashlib.sha256(response.content).hexdigest()
    if digest!='ee37ab95d6ecd202f86ae954ad23d240559d684b671691eae4255a40840fd156':
        raise RuntimeError('Hyrise archive checksum mismatch')
    destination.mkdir(parents=True,exist_ok=True)
    records=[]
    with zipfile.ZipFile(io.BytesIO(response.content)) as archive:
        for name in archive.namelist():
            relative='/'.join(name.split('/')[1:])
            if relative=='LICENSE' or (relative.startswith('selection/') and relative.endswith('.py')):
                if '..' in relative.split('/'):
                    raise ValueError('Unsafe archive path')
                target=destination/relative;target.parent.mkdir(parents=True,exist_ok=True)
                target.write_bytes(archive.read(name))
                records.append({'file':relative,'sha256':hashlib.sha256(target.read_bytes()).hexdigest()})
    save_json(destination/'source.json',{'repository':'hyrise/index_selection_evaluation','commit':commit,'url':url,'archive_sha256':digest,'files':records})
    return destination

def greedy(row,masks):
    lookup={int(m):i for i,m in enumerate(masks)}
    current=0;checked={0}
    while True:
        options=[lookup[int(masks[current])|(1<<i)] for i in range(len(INDEXES)) if not int(masks[current])&(1<<i) and int(masks[current])|(1<<i) in lookup]
        checked.update(options)
        if not options:
            return current,len(checked)
        best=max(options,key=lambda i:(float(row[i]),-i))
        if row[best]<=row[current]+1e-9:
            return current,len(checked)
        current=best

def supabase(record,masks,suggestions):
    scores=np.zeros(len(INDEXES))
    for qi,weight in enumerate(record['weights']):
        match=next(r for r in suggestions if r['scale_index']==record['scale_index'] and r['bank_index']==record['bank_index'] and r['query_index']==qi)
        if match['matched']:
            gain=max(0.,match['cost_before']-match['cost_after'])*weight/len(match['matched'])
            scores[match['matched']]+=gain
    matrix=bits(masks)
    return int(np.argmax(matrix@scores-matrix.sum(1)*1e-8))

def hyrise_drop(config,records):
    """Run the pinned, unchanged Hyrise Drop heuristic through a cost adapter.

    Only its dependency-injected initialization is bypassed. The upstream
    _calculate_best_indexes method executes unchanged. Our adapter supplies the
    shared catalog, workload weights, storage/write penalty, and an additional
    budget constraint enforced by decreasing the final cardinality if necessary.
    This is not IBM DB2 or an unmodified end-to-end vendor advisor.
    """
    result_path=OUT/'hyrise_drop.json'
    if result_path.exists():
        return json.loads(result_path.read_text(encoding='utf-8'))
    vendor=ensure_hyrise()
    sys.path.insert(0,str(vendor))
    from selection.algorithms.drop_heuristic_algorithm import DropHeuristicAlgorithm
    class Workload:
        def potential_indexes(self):
            return list(range(len(INDEXES)))
    output=[];extra=[]
    selected_records=[r for r in records if r['split'] in ('test','ood')]
    for si,scale in enumerate(config.scales):
        with study_connect(scale) as conn:
            for bi in sorted({r['bank_index'] for r in selected_records}):
                bank_records=[r for r in selected_records if r['scale_index']==si and r['bank_index']==bi]
                if not bank_records:
                    continue
                bank=json.loads((OUT/'banks.json').read_text())[bi]
                planner=Planner(conn,bank['queries']);planner.hide_physical()
                with np.load(OUT/'planner_tables.npz') as saved:
                    index_sizes=saved['index_sizes'][si]
                    allowed_masks=set(map(int,saved['masks']))
                for record in bank_records:
                    weights=np.asarray(record['weights'])
                    base=float(planner.costs(0)@weights)
                    coefficient=config.storage_penalty+config.write_penalty*record['write_fraction']
                    calls=[0]
                    class CostAdapter:
                        def calculate_cost(self,workload,indexes,store_size=False):
                            calls[0]+=1
                            ids=list(indexes)
                            mask=sum(1<<i for i in ids)
                            return float(planner.costs(mask)@weights)/base+coefficient*sum(index_sizes[i] for i in ids)/config.budget_bytes(scale)
                    start=time.perf_counter()
                    selected=set()
                    for count in range(config.max_indexes,0,-1):
                        algorithm=DropHeuristicAlgorithm.__new__(DropHeuristicAlgorithm)
                        algorithm.parameters={'max_indexes':count}
                        algorithm.cost_evaluation=CostAdapter()
                        selected=algorithm._calculate_best_indexes(Workload())
                        if sum(index_sizes[i] for i in selected)<=config.budget_bytes(scale) and sum(1<<i for i in selected) in allowed_masks:
                            break
                    if sum(index_sizes[i] for i in selected)>config.budget_bytes(scale) or sum(1<<i for i in selected) not in allowed_masks:
                        selected=set()
                    mask=sum(1<<i for i in selected)
                    output.append({'split':record['split'],'context':record['context'],'mask':mask,'seconds':time.perf_counter()-start,'configuration_requests':calls[0]})
                for mask,costs in planner.cache.items():
                    extra.append({'scale_index':si,'bank_index':bi,'mask':mask,'costs':costs.tolist()})
                planner.close()
                print(f'Hyrise Drop: SF={scale}/{bank["id"]}; cached {len(planner.cache)} configurations',flush=True)
    save_json(result_path,output)
    save_json(OUT/'hyrise_extra_costs.json',extra)
    return output
