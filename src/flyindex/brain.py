"""Sparse whole-brain LIF reservoir based on Shiu et al., FlyWire v783.

The signed anatomical weights are fixed. SQL input and population readout are
engineering interfaces, not anatomical sensory or motor pathways. This is a
1 ms discretization, not a claim of exact Brian2 trajectory equivalence.
"""
from __future__ import annotations
import hashlib
import json
import time
import numpy as np
import pandas as pd
from scipy import sparse
from .config import ROOT, save_json

MODEL_VERSION = 1

def event_arrivals(outgoing,spikes):
    """Sum only firing source columns of a CSC matrix; same synaptic operator."""
    if outgoing.nnz==0:
        return np.zeros(outgoing.shape[0],dtype=np.float32)
    sources=np.flatnonzero(spikes)
    if not len(sources):
        return np.zeros(outgoing.shape[0],dtype=np.float32)
    # The simulation produces binary spikes. A general weighted vector is also
    # supported, making this operator directly testable against matrix @ vector.
    return np.asarray(outgoing[:,sources]@spikes[sources],dtype=np.float32).ravel()

def linear_lif_step(v, g, refractory, arrivals, dt=1.0):
    """Exact subthreshold integration with exponentially decaying synaptic drive.

    Voltages are in mV relative to the -52 mV resting potential. Refractory
    counters are in simulation steps. Synaptic arrivals are delivered at the
    start of a step; conductance is frozen during refractoriness, as upstream.
    """
    active = refractory <= 0
    g = g + arrivals
    em = np.float32(np.exp(-dt/20.0))
    es = np.float32(np.exp(-dt/5.0))
    coupling = np.float32((es-em)/(1.0-20.0/5.0))
    v = np.where(active, v*em + g*coupling, v)
    g = np.where(active, g*es, g)
    refractory = np.maximum(refractory-1,0)
    return v, g, refractory

class FlyBrain:
    def __init__(self, config, variant='flywire', *, propagation='dense'):
        self.config=config
        self.variant=variant
        if propagation not in ('dense','event'):
            raise ValueError(propagation)
        self.propagation=propagation
        data=ROOT/'data/connectome'
        source=json.loads((data/'source.json').read_text())
        neurons=pd.read_csv(data/'Completeness_783.csv',index_col=0)
        edges=pd.read_parquet(data/'Connectivity_783.parquet')
        self.n=len(neurons)
        pre=edges['Presynaptic_Index'].to_numpy(dtype=np.int32)
        post=edges['Postsynaptic_Index'].to_numpy(dtype=np.int32)
        weights=edges['Excitatory x Connectivity'].to_numpy(dtype=np.float32)*np.float32(0.275)
        if pre.min()<0 or post.min()<0 or pre.max()>=self.n or post.max()>=self.n:
            raise ValueError('Connectome neuron indices do not match completeness table')
        nonzero=weights!=0
        pre=pre[nonzero]; post=post[nonzero]; weights=weights[nonzero]
        if variant=='shuffled':
            # Reassign existing destination stubs: preserve source out-degree,
            # destination in-degree and signed outgoing weights before coalescing.
            post=np.random.default_rng(config.brain_seed+1).permutation(post)
        elif variant not in ('flywire','disconnected'):
            raise ValueError(variant)
        self.matrix=sparse.coo_matrix((weights,(post,pre)),shape=(self.n,self.n)).tocsr()
        self.matrix.eliminate_zeros()
        if variant=='disconnected':
            self.matrix=sparse.csr_matrix((self.n,self.n),dtype=np.float32)
        self.outgoing=self.matrix.tocsc() if propagation=='event' else None
        rng=np.random.default_rng(config.brain_seed)
        self.sensors=rng.choice(self.n,min(config.sensor_neurons,self.n),replace=False)
        self.sensor_dims=np.arange(len(self.sensors))%13
        rng.shuffle(self.sensor_dims)
        self.pool=rng.integers(0,config.readout_neurons,size=self.n,dtype=np.int32)
        self.pool_sizes=np.maximum(np.bincount(self.pool,minlength=config.readout_neurons),1)
        self.root_ids=neurons.index.to_numpy()
        self.metadata={'variant':variant,'neurons':self.n,'nonzero_connections':int(self.matrix.nnz),'positive_connections':int((self.matrix.data>0).sum()),'negative_connections':int((self.matrix.data<0).sum()),'source_commit':source['commit'],'source_files':source['files'],'model_version':MODEL_VERSION,'dt_ms':config.dt_ms,'duration_ms':config.brain_ms,'parameters':{'v_rest_mv':-52,'v_reset_mv':-52,'v_threshold_mv':-45,'tau_membrane_ms':20,'tau_synapse_ms':5,'refractory_ms':2.2,'delay_ms':1.8,'weight_per_synapse_mv':0.275},'sensor_flywire_ids':[str(i) for i in self.root_ids[self.sensors]],'input_interface':'arbitrary seeded neurons; Poisson stimulation; no anatomical sensory mapping','readout':'seeded population means of firing rates and membrane potentials'}
        self.metadata['propagation']=propagation
        print(f'{variant}: {self.n:,} neurons; {self.matrix.nnz:,} signed nonzero connections; propagation={propagation}',flush=True)

    def encode(self, context):
        c=self.config
        steps=int(round(c.brain_ms/c.dt_ms))
        delay=max(1,int(round(1.8/c.dt_ms)))
        ref_steps=int(np.ceil(2.2/c.dt_ms))
        rng=np.random.default_rng(c.brain_seed+2)
        # Common random numbers across contexts and ablations isolate the effect
        # of workload/graph; they do not expose rewards or test-set statistics.
        rates=15.0+450.0*np.asarray(context)[self.sensor_dims]
        probability=1.0-np.exp(-rates*c.dt_ms/1000)
        v=np.zeros(self.n,dtype=np.float32)
        g=np.zeros_like(v)
        refractory=np.zeros(self.n,dtype=np.int16)
        spikes=np.zeros((delay,self.n),dtype=np.float32)
        counts=np.zeros(self.n,dtype=np.float32)
        for t in range(steps):
            arrivals=event_arrivals(self.outgoing,spikes[t%delay]) if self.propagation=='event' else self.matrix @ spikes[t%delay]
            v,g,refractory=linear_lif_step(v,g,refractory,arrivals,c.dt_ms)
            stimulation=rng.random(len(self.sensors))<probability
            v[self.sensors[stimulation]]+=np.float32(0.275*250)
            fired=(v>7.0)&(refractory<=0)
            # Upstream Poisson targets have no refractory period.
            fired[self.sensors]=v[self.sensors]>7.0
            counts+=fired
            spikes[t%delay]=fired
            v[fired]=0
            g[fired]=0
            refractory[fired]=ref_steps
            refractory[self.sensors]=0
        rate=np.bincount(self.pool,weights=counts,minlength=c.readout_neurons)/self.pool_sizes*(1000/c.brain_ms)
        potential=np.bincount(self.pool,weights=v,minlength=c.readout_neurons)/self.pool_sizes
        return np.concatenate([rate,potential]).astype(np.float32), {'spikes':int(counts.sum()),'active_neurons':int((counts>0).sum()),'mean_hz':float(counts.mean()*1000/c.brain_ms),'non_sensor_spikes':int(counts.sum()-counts[self.sensors].sum())}

def make_features(config, contexts, variant='flywire'):
    digest=hashlib.sha256(b''.join(contexts[k].tobytes() for k in contexts)).hexdigest()[:12]
    source=json.loads((ROOT/'data/connectome/source.json').read_text())
    key=f'{config.fingerprint()}-{digest}-{source["commit"][:10]}-v{MODEL_VERSION}-{variant}'
    path=ROOT/'artifacts/cache'/f'features-{key}.npz'
    metadata_path=ROOT/'artifacts'/f'brain-{variant}.json'
    if path.exists():
        print(f'Using cached {variant} features',flush=True)
        with np.load(path) as a:
            return {k:a[k] for k in contexts}
    brain=FlyBrain(config,variant)
    features={}; activities={}; started=time.perf_counter()
    for split, samples in contexts.items():
        values=[]; stats=[]
        for i, context in enumerate(samples):
            feature,activity=brain.encode(context)
            values.append(feature); stats.append(activity)
            if i%16==0 or i+1==len(samples):
                print(f'{variant}/{split}: {i+1}/{len(samples)}; active={activity["active_neurons"]:,}; elapsed={time.perf_counter()-started:.1f}s',flush=True)
        features[split]=np.asarray(values)
        activities[split]=stats
    brain.metadata['feature_seconds']=time.perf_counter()-started
    brain.metadata['activity']=activities
    # Normalization is fitted on training features only, then frozen.
    mean=features['train'].mean(axis=0)
    scale=np.maximum(features['train'].std(axis=0),0.1)
    features={k:np.clip((v-mean)/scale,-10,10).astype(np.float32) for k,v in features.items()}
    np.savez_compressed(path,**features,mean=mean,scale=scale)
    np.savez_compressed(ROOT/'artifacts/models'/f'encoder-{variant}.npz',mean=mean,scale=scale)
    save_json(metadata_path,brain.metadata)
    return features
