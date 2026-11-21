from __future__ import annotations
import numpy as np
from .workload import CANDIDATES, mask_bits

def greedy_actions(reward_matrix,masks,max_indexes):
    lookup={int(mask):i for i,mask in enumerate(masks)}
    actions=[]
    for row in reward_matrix:
        mask=0
        for _ in range(max_indexes):
            current=lookup[mask]
            choices=[lookup[mask|(1<<i)] for i in range(len(CANDIDATES)) if not mask&(1<<i) and mask|(1<<i) in lookup]
            if not choices:
                break
            best=max(choices,key=lambda a:row[a])
            if row[best]<=row[current]+1e-9:
                break
            mask=int(masks[best])
        actions.append(lookup[mask])
    return np.asarray(actions,dtype=int)

def supabase_actions(contexts,masks,suggestions):
    """Budget adapter: rank shared candidates by frequency-weighted advisor gain.

    Supabase is a per-query advisor with no workload-wide storage budget. This
    explicit adapter keeps its real recommendations inside the common action
    space; it is not a reproduction of a separate published workload advisor.
    """
    contributions=np.zeros((len(suggestions),len(CANDIDATES)))
    for q,r in enumerate(suggestions):
        ids=r['matched_candidates']
        if ids:
            gain=max(0,r['cost_before']-r['cost_after'])
            contributions[q,ids]=gain/len(ids)
    scores=contexts[:,:len(suggestions)] @ contributions
    bits=mask_bits(masks)
    # Tie-break toward fewer indexes so zero-score indexes are not installed.
    return np.argmax(scores @ bits.T - bits.sum(axis=1)[None,:]*1e-6,axis=1)
