from dataclasses import replace
import numpy as np
import pytest
from scipy.integrate import solve_ivp
from stable_baselines3.common.env_checker import check_env
from flyindex.brain import linear_lif_step
from flyindex.config import Config
from flyindex.deployment import parse_workload
from flyindex.learning import IndexBandit
from flyindex.workload import all_masks, make_contexts, mask_bits, rewards
from flyindex.baselines import greedy_actions, supabase_actions

@pytest.mark.parametrize('v0,g0',[(2.,4.),(-3.,-10.),(0.,25.)])
def test_lif_matches_independent_ode_solution(v0,g0):
    reference=solve_ivp(lambda t,y:[(-y[0]+y[1])/20,-y[1]/5],(0,1),[v0,g0],rtol=1e-10,atol=1e-12).y[:,-1]
    v,g,_=linear_lif_step(np.array([v0],np.float32),np.array([g0],np.float32),np.array([0]),np.array([0]))
    np.testing.assert_allclose([v[0],g[0]],reference,rtol=1e-6,atol=1e-6)

def test_refractory_freezes_subthreshold_state_but_receives_synapses():
    v,g,r=linear_lif_step(np.array([2.]),np.array([4.]),np.array([2]),np.array([3.]))
    assert v[0]==2 and g[0]==7 and r[0]==1

def test_action_space_contains_empty_and_all_feasible_cardinalities():
    masks=all_masks()
    assert len(masks)==93 and masks[0]==0 and len(set(masks))==93
    assert mask_bits(masks).sum(axis=1).max()==3

def test_reward_respects_baseline_and_write_penalty():
    c=Config()
    x=np.zeros((2,13),np.float32);x[:,0]=1;x[1,-1]=.5
    costs=np.full((3,12),100.);costs[1]=50;costs[2]=120
    sizes=np.array([0,8*2**20,8*2**20])
    r=rewards(x,costs,sizes,c)
    np.testing.assert_allclose(r[:,0],0)
    assert 0<r[1,1]<r[0,1]<.5
    assert (r[:,2]<0).all()

def test_context_splits_are_distinct_and_reproducible():
    a=make_contexts(Config());b=make_contexts(Config())
    for name in a:
        np.testing.assert_array_equal(a[name],b[name])
        np.testing.assert_allclose(a[name][:,:12].sum(1),1,atol=1e-6)
    assert not np.array_equal(a['test'],a['validation'])
    assert a['ood'][:,-1].min()>.25

def test_gym_environment_is_terminal_and_emits_only_selected_reward():
    x=np.array([[0.,1.],[1.,0.]],np.float32)
    r=np.array([[.2,.4],[-.1,.6]],np.float32)
    env=IndexBandit(x,r)
    check_env(env,warn=True)
    obs,info=env.reset(seed=10)
    index=int(np.flatnonzero((x==obs).all(1))[0])
    _,reward,terminated,truncated,info=env.step(1)
    assert reward==pytest.approx(r[index,1]) and terminated and not truncated
    assert info=={}
    with pytest.raises(ValueError):
        env.step(100)

def test_greedy_stops_when_indexes_are_harmful():
    masks=np.array([0,1,2,3])
    r=np.array([[0,-.1,-.2,-.05],[0,.4,.2,.3]])
    np.testing.assert_array_equal(greedy_actions(r,masks,2),[0,1])

def test_supabase_adapter_does_not_add_unrecommended_indexes():
    x=np.array([[1.,0.]],dtype=np.float32)
    rows=[{'matched_candidates':[0],'cost_before':10,'cost_after':5}]
    chosen=supabase_actions(x,np.array([0,1,2,3]),rows)
    assert int(chosen[0])==1
    rows[0]['matched_candidates']=[]
    assert int(supabase_actions(x,np.array([0,1,2,3]),rows)[0])==0

@pytest.mark.parametrize('value',[
    {'frequencies':{}},
    {'frequencies':{'unknown':1}},
    {'frequencies':{'customer_orders':-1}},
    {'frequencies':{'customer_orders':float('nan')}},
    {'frequencies':{'customer_orders':1},'write_fraction':1.1},
])
def test_invalid_workload_rejected(value):
    with pytest.raises(ValueError):
        parse_workload(value)

def test_workload_counts_normalized():
    x=parse_workload({'frequencies':{'customer_orders':2,'product_items':6},'write_fraction':.1})
    assert x[0]==.25 and x[4]==.75 and x[-1]==pytest.approx(.1)

def test_rl_readout_learns_a_contextual_choice_and_restores_checkpoint(tmp_path,monkeypatch):
    import flyindex.learning as learning
    (tmp_path/'artifacts/models').mkdir(parents=True)
    monkeypatch.setattr(learning,'ROOT',tmp_path)
    x=np.array([[.1],[.9]],np.float32)
    r=np.array([[1.,0.],[0.,1.]],np.float32)
    c=replace(Config(),steps=2500)
    model,stats=learning.train_agent(c,'test_linear',11,{'train':x,'validation':x},{'train':r,'validation':r})
    actions,_=model.predict(x,deterministic=True)
    np.testing.assert_array_equal(actions,[0,1])
    assert stats['best_validation_reward']==1

def test_readout_projection_is_fitted_without_test_statistics(tmp_path,monkeypatch):
    import flyindex.learning as learning
    (tmp_path/'artifacts/models').mkdir(parents=True)
    monkeypatch.setattr(learning,'ROOT',tmp_path)
    rng=np.random.default_rng(50)
    features={k:rng.normal(size=(n,8)).astype(np.float32) for k,n in [('train',32),('validation',8),('test',8)]}
    first=learning.project_readout(features,'first',components=4)
    changed={**features,'test':features['test']*1000+9000}
    second=learning.project_readout(changed,'second',components=4)
    np.testing.assert_array_equal(first['train'],second['train'])
    np.testing.assert_array_equal(first['validation'],second['validation'])
    assert first['train'].shape==(32,4)

def test_hypopg_is_session_local_and_does_not_build_physical_index():
    from flyindex.database import connect
    import psycopg
    try:
        conn=connect(Config())
    except psycopg.OperationalError:
        pytest.skip('Local PostgreSQL is stopped')
    with conn:
        if not conn.execute("SELECT to_regclass('orders')").fetchone()[0]:
            pytest.skip('Experiment schema not prepared')
        before=conn.execute("SELECT count(*) FROM pg_indexes WHERE tablename='orders'").fetchone()[0]
        conn.execute("SELECT hypopg_create_index('CREATE INDEX ON orders (customer_id)')")
        assert conn.execute('SELECT count(*) FROM hypopg()').fetchone()[0]==1
        assert conn.execute("SELECT count(*) FROM pg_indexes WHERE tablename='orders'").fetchone()[0]==before
    with connect(Config()) as other:
        assert other.execute('SELECT count(*) FROM hypopg()').fetchone()[0]==0
