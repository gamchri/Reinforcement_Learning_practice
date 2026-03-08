from __future__ import annotations

from typing import Generic, override

from rl.core.recorder import Recorder
from rl.envs.bandit_env import BanditEnv
from rl.agents.bandit_agent import BanditAgent
from rl.types import S, A, R

class BanditRecorder(Recorder, Generic[S, A, R]):
    @override
    def __init__(self, Env : BanditEnv, Agent : BanditAgent):
        super().__init__(Env, Agent)
        self.average_reward = Env.xp.zeros(Env.steps)
        self.optimal_ratio = Env.xp.zeros(Env.steps)
        
    @override
    def record(self, state : S, action : A, reward : R):
        self.average_reward[self.Env.step_count-1] = reward.mean(axis=0)
        self.optimal_ratio[self.Env.step_count-1] = (action == self.Env.optimals).mean()
        
    @override
    def get(self):
        return self.average_reward, self.optimal_ratio