from dataclasses import replace
import numpy as np
import pandas as pd
import pytest
from flyindex.research_workload import StudyConfig,INDEXES,banks,contexts,configuration_masks,reward_matrix
from flyindex.research_learning import shortlist,apply_encoder
from flyindex.research_evaluation import paired_interval

def test_event_synaptic_operator_matches_dense_with_signed_weights():
    from scipy import sparse
    from flyindex.brain import event_arrivals
    rng=np.random.default_rng(30)
    matrix=sparse.random(200,200,density=.05,random_state=rng,data_rvs=lambda n:rng.normal(size=n)).astype(np.float32).tocsr()
    for firing in [0,.01,.2,1.]:
        vector=(rng.random(200)<firing).astype(np.float32)
        np.testing.assert_allclose(event_arrivals(matrix.tocsc(),vector),matrix@vector,atol=1e-6)

def test_study_contexts_are_parameter_heldout_and_align_with_records():
    c=StudyConfig();b=banks(c);x,records=contexts(c,b)
    assert len(b)==14 and x['train'].shape==(256,13) and x['test'].shape==(128,13)
    hashes={s:{h for bank in b if bank['split']==s for h in bank['query_sha256']} for s in x}
    for a in hashes:
        for other in hashes:
            if a!=other:
                assert hashes[a].isdisjoint(hashes[other])
    for s,values in x.items():
        rows=[r for r in records if r['split']==s]
        assert len(values)==len(rows)
        for i,r in enumerate(rows):
            assert r['context']==i
            np.testing.assert_allclose(values[i,:8],r['weights'],atol=1e-7)
        np.testing.assert_allclose(values[:,:8].sum(1),1,atol=1e-6)
    for scale in c.scales:
        first=[r for r in records if r['split']=='test' and r['scale']==scale][:4]
        assert len({r['bank_id'] for r in first})==4

def test_twelve_candidate_masks_and_covering_indexes():
    masks=configuration_masks()
    assert len(INDEXES)==12 and len(masks)==299 and masks[0]==0
    assert max(int(m).bit_count() for m in masks)==3
    assert any('INCLUDE' in i.ddl for i in INDEXES)

@pytest.mark.parametrize('k',[2,4,8,16,100])
def test_shortlist_contains_argmax_empty_and_has_no_duplicates(k):
    scores=np.random.default_rng(29).normal(size=23)
    selected=shortlist(scores,k)
    assert len(selected)==min(k,len(scores)) and len(set(selected))==len(selected)
    assert 0 in selected and int(scores.argmax()) in selected

def test_hybrid_never_reduces_exact_optimizer_reward():
    rng=np.random.default_rng(89)
    for _ in range(100):
        scores=rng.normal(size=30);reward=rng.normal(size=30);reward[0]=0
        selected=shortlist(scores,8)
        chosen=selected[np.argmax(reward[selected])]
        assert reward[chosen]>=reward[scores.argmax()] and reward[chosen]>=0

def test_sticky_shortlist_includes_incumbent():
    scores=np.arange(30.)
    s=shortlist(scores,8,incumbent=11)
    assert {0,11,29}.issubset(s) and len(s)==8
    with pytest.raises(ValueError):
        shortlist(scores,2,incumbent=11)

def test_study_reward_matches_manual_calculation():
    c=StudyConfig()
    records=[{'split':'train','weights':[1,0,0,0,0,0,0,0],'scale_index':0,'bank_index':0,'write_fraction':.2,'scale':.1}]
    costs=np.full((2,1,2,8),100.);costs[:,:,1,:]=40
    sizes=np.array([[0,12*2**20],[0,36*2**20]])
    r=reward_matrix(c,records,costs,sizes)['train'][0]
    np.testing.assert_allclose(r,[0,.6-(.02+.25*.2)*12/48],atol=1e-7)

def test_encoder_is_the_same_for_vector_and_batch():
    rng=np.random.default_rng(90)
    raw=rng.normal(size=(10,8)).astype(np.float32)
    e={'mean':np.zeros(8),'scale':np.ones(8),'pca_mean':np.ones(8)*.2,'projection':rng.normal(size=(8,3)),'pca_scale':np.ones(3)*2}
    batch=apply_encoder(raw,e)
    singles=np.array([apply_encoder(row,e) for row in raw])
    np.testing.assert_allclose(batch,singles,atol=1e-6)

def test_paired_statistics_preserve_pairing_and_cluster_banks():
    rows=[]
    for seed in [11,23]:
        for bank in ['test_0','test_1']:
            for context in [0,1,2]:
                for method,reward in [('a',.4),('b',.3)]:
                    rows.append({'split':'test','scale':.1,'bank_id':bank,'context':context,'seed':seed,'method':method,'reward':reward})
    frame=pd.DataFrame(rows);r=paired_interval(frame,'a','b',draws=100)
    assert r['mean_difference']==pytest.approx(.1)
    assert r['ci95_low']==pytest.approx(.1) and r['ci95_high']==pytest.approx(.1)
    assert r['parameter_banks_per_scale']=={'0.1':2}
    with pytest.raises(ValueError):
        paired_interval(frame.drop(index=0),'a','b',draws=10)

def test_planner_hides_physical_indexes_and_resets_state(monkeypatch):
    import psycopg
    from flyindex.database import connect
    from flyindex.config import Config
    from flyindex.research_workload import ResearchIndex
    import flyindex.research_database as module
    try:
        conn=connect(Config())
    except psycopg.OperationalError:
        pytest.skip('Local PostgreSQL is stopped')
    index=ResearchIndex('fr_test_temp',('id',))
    monkeypatch.setattr(module,'INDEXES',(index,))
    with conn:
        conn.execute('CREATE TEMP TABLE fr_test_temp AS SELECT i AS id FROM generate_series(1,5000) i')
        conn.execute(index.ddl)
        conn.execute('ANALYZE fr_test_temp')
        query='SELECT id FROM fr_test_temp WHERE id=42'
        physical=conn.execute('EXPLAIN (FORMAT JSON) '+query).fetchone()[0][0]['Plan']['Total Cost']
        planner=module.Planner(conn,[query]);planner.hide_physical()
        hidden=planner.costs(0)[0]
        hypothetical=planner.costs(1)[0]
        assert hidden>physical and hypothetical<hidden
        calls=planner.explain_calls;planner.costs(1)
        assert planner.explain_calls==calls
        planner.close()
        assert conn.execute('SELECT count(*) FROM hypopg()').fetchone()[0]==0
        restored=conn.execute('EXPLAIN (FORMAT JSON) '+query).fetchone()[0][0]['Plan']['Total Cost']
        assert restored==pytest.approx(physical)

def test_bootstrap_preserves_the_same_parameter_bank_across_scales():
    rows=[]
    for scale,sign in [(.1,1),(.3,-1)]:
        for bank,value in [('test_0',.1),('test_1',.2)]:
            for method,reward in [('a',sign*value),('b',0.)]:
                rows.append({'split':'test','scale':scale,'bank_id':bank,'context':0 if bank=='test_0' else 1,'seed':11,'method':method,'reward':reward})
    r=paired_interval(pd.DataFrame(rows),'a','b',draws=100)
    assert r['ci95_low']==pytest.approx(0,abs=1e-12)
    assert r['ci95_high']==pytest.approx(0,abs=1e-12)

def test_live_hybrid_verification_preserves_physical_indexes():
    import json
    import psycopg
    from flyindex.config import ROOT,Config
    from flyindex.database import connect
    from flyindex.deployment import verify_ranked_proposals,parse_workload
    path=ROOT/'artifacts/candidate_space.json'
    if not path.exists():
        pytest.skip('Original experiment catalog is unavailable')
    try:
        conn=connect(Config())
    except psycopg.OperationalError:
        pytest.skip('Local PostgreSQL is stopped')
    with conn:
        before=conn.execute("SELECT indexname,indexdef FROM pg_indexes WHERE indexname LIKE 'fi_%' ORDER BY indexname").fetchall()
    catalog=json.loads(path.read_text())
    action=catalog['masks'].index(1)
    scores=np.zeros(len(catalog['masks']));scores[action]=1
    context=parse_workload({'frequencies':{'customer_orders':1},'write_fraction':0})
    result=verify_ranked_proposals(Config(),context,catalog,scores,2)
    assert result['action']==action and result['cost_after']<result['cost_before']
    assert result['verified_configurations']==2 and result['planner_explain_calls']==24
    with connect(Config()) as conn:
        after=conn.execute("SELECT indexname,indexdef FROM pg_indexes WHERE indexname LIKE 'fi_%' ORDER BY indexname").fetchall()
        assert before==after and conn.execute('SELECT count(*) FROM hypopg()').fetchone()[0]==0

def test_live_verification_requires_a_slot_for_the_empty_guard():
    from flyindex.deployment import verify_ranked_proposals
    from flyindex.config import Config
    with pytest.raises(ValueError):
        verify_ranked_proposals(Config(),np.zeros(13),{},np.zeros(4),1)
