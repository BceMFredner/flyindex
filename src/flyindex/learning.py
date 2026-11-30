from __future__ import annotations
import time
import hashlib
import json
import gymnasium as gym
from gymnasium import spaces
import numpy as np
import torch
from stable_baselines3 import DQN
from stable_baselines3.common.callbacks import BaseCallback
from .config import ROOT, save_json

def project_readout(features, variant, components=32):
    """Train-only PCA limits the rank of the plastic linear population readout.

    The composition PCA -> linear head remains a linear readout of brain
    activity. No raw SQL features are appended and no rewards fit the PCA.
    """
    train=features['train']
    mean=train.mean(axis=0)
    _,_,vt=np.linalg.svd(train-mean,full_matrices=False)
    projection=vt[:min(components,len(vt))].T.astype(np.float32)
    scale=np.maximum(((train-mean) @ projection).std(axis=0),0.1)
    transformed={k:np.clip(((v-mean) @ projection)/scale,-10,10).astype(np.float32) for k,v in features.items()}
    np.savez_compressed(ROOT/'artifacts/models'/f'projection-{variant}.npz',mean=mean,projection=projection,scale=scale)
    return transformed

class IndexBandit(gym.Env):
    """One-step RL: workload -> feasible index configuration -> terminal reward.

    Rewards are observable only for the chosen action. All planner configurations
    are precomputed to avoid rebuilding a database during every training episode.
    This is a contextual bandit, not a multi-step index-maintenance MDP.
    """
    metadata={'render_modes':[]}

    def __init__(self, observations, rewards):
        super().__init__()
        self.observations=np.asarray(observations,dtype=np.float32)
        self.rewards=np.asarray(rewards,dtype=np.float32)
        if len(self.observations)!=len(self.rewards):
            raise ValueError('Observation/reward sample counts differ')
        self.observation_space=spaces.Box(-10,10,shape=(self.observations.shape[1],),dtype=np.float32)
        self.action_space=spaces.Discrete(self.rewards.shape[1])
        self.index=0

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.index=int(self.np_random.integers(len(self.observations)))
        return self.observations[self.index].copy(), {}

    def step(self, action):
        if not self.action_space.contains(action):
            raise ValueError(f'Invalid action {action}')
        reward=float(self.rewards[self.index,int(action)])
        return self.observations[self.index].copy(), reward, True, False, {}

class ValidationCallback(BaseCallback):
    def __init__(self, observations, rewards, path, every=5000):
        super().__init__()
        self.observations=observations
        self.rewards=rewards
        self.path=path
        self.every=every
        self.best=-np.inf
        self.history=[]

    def _on_step(self):
        if self.num_timesteps%self.every==0:
            actions,_=self.model.predict(self.observations,deterministic=True)
            value=float(self.rewards[np.arange(len(actions)),actions].mean())
            self.history.append({'steps':self.num_timesteps,'validation_reward':value,'exploration_rate':float(self.model.exploration_rate)})
            if value>self.best:
                self.best=value
                self.model.save(self.path)
            print(f'  steps={self.num_timesteps:,}, validation reward={value:.4f}, best={self.best:.4f}',flush=True)
        return True

def train_agent(config, variant, seed, features, reward_splits, *, output_dir=None):
    torch.set_num_threads(2)
    folder=output_dir if output_dir is not None else ROOT/'artifacts/models'
    folder.mkdir(parents=True,exist_ok=True)
    path=folder/f'{variant}-{seed}'
    stats_path=path.with_suffix('.json')
    fingerprint=hashlib.sha256(features['train'].tobytes()+features['validation'].tobytes()+reward_splits['train'].tobytes()+reward_splits['validation'].tobytes()).hexdigest()
    if path.with_suffix('.zip').exists() and stats_path.exists():
        stats=json.loads(stats_path.read_text())
        if stats.get('config_fingerprint')==config.fingerprint() and stats.get('training_fingerprint')==fingerprint:
            print(f'Using checkpoint {variant}/{seed}',flush=True)
            return DQN.load(path,device='cpu'),stats
    env=IndexBandit(features['train'],reward_splits['train'])
    callback=ValidationCallback(features['validation'],reward_splits['validation'],path,every=max(500,config.steps//6))
    # Linear plastic readout for spiking reservoirs; ordinary DQN MLP for raw SQL.
    architecture=[64,64] if variant=='dqn_mlp' else []
    model=DQN('MlpPolicy',env,learning_rate=0.001,buffer_size=min(config.steps,30000),learning_starts=min(1500,config.steps//10),batch_size=128,tau=1.0,gamma=0.0,train_freq=4,gradient_steps=1,target_update_interval=1000,exploration_fraction=0.85,exploration_initial_eps=1.0,exploration_final_eps=0.10,policy_kwargs={'net_arch':architecture},seed=seed,device='cpu',verbose=0)
    print(f'Training {variant}/{seed}: {config.steps:,} episodes, {env.action_space.n} feasible actions',flush=True)
    t=time.perf_counter()
    model.learn(total_timesteps=config.steps,callback=callback)
    if not path.with_suffix('.zip').exists():
        model.save(path)
    stats={'variant':variant,'seed':seed,'seconds':time.perf_counter()-t,'episodes':config.steps,'best_validation_reward':callback.best,'history':callback.history,'config_fingerprint':config.fingerprint(),'training_fingerprint':fingerprint,'architecture':architecture,'algorithm':'Stable-Baselines3 DQN, gamma=0 (contextual bandit)','observation_features':features['train'].shape[1]}
    save_json(stats_path,stats)
    return DQN.load(path,device='cpu'),stats
