from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Protocol, TypeVar, Generic, override

from rl.core.agent import Agent
import rl.protocols.strategy as st
from rl.types import S, A, R

Value=TypeVar("Value")

class InitialValue(Protocol):
    def __call__(self) -> Value : ...

@dataclass
class BanditAgent(Agent, Generic[Value, S, A, R]):
    initial_value : InitialValue[Value]

    @override
    def reset(self):
        super().reset()
        self.values = self.initial_value(self)
        self.values_shape = self.values.shape
        self.values_row_shape = self.xp.arange(self.cfg.num_cases)
    
    @staticmethod
    def policy_EpsilonGreedy(epsilon : float, tie_breaking : bool = False):
        def func(self, state : S):
            random_values=self.xp.random.random(self.cfg.num_cases)
            if tie_breaking:
                values_noise = self.xp.random.random(self.values_shape, dtype=self.xp.float32) * self.xp.float32(1e-9)
                values_max_idx = self.xp.argmax(self.values + values_noise, axis=1)
            else:
                values_max_idx = self.xp.argmax(self.values, axis=1)
            random_idx=self.xp.random.randint(0, self.cfg.num_actions, self.cfg.num_cases)
            return self.xp.where(random_values<self.xp.float32(epsilon), random_idx, values_max_idx)
        return func
    
    @staticmethod
    class update_SampleAverage(Generic[S, A, R]):
        def __init__(self):
            self._initialized = False
        
        def reset(self, agent : BanditAgent):
            self.xp = agent.xp

            self.values_count = self.xp.zeros(agent.values_shape, dtype = self.xp.int32)

            self._initialized = True
        
        def __call__(
            self,
            agent,
            state: S,
            action: A,
            reward: R,
            next_state: S,
            done: bool
        ) -> None: 
            if not self._initialized:
                self.reset(agent)
            
            self.values_count[agent.values_row_shape, action] += 1 # 선택한 action cnt 갱신
            agent.values[agent.values_row_shape, action] += (reward - agent.values[agent.values_row_shape, action]) / self.values_count[agent.values_row_shape, action]
    
    @staticmethod
    def value_SetConstant(value : float):
        def func(self):
            return self.xp.full((self.cfg.num_cases, self.cfg.num_actions), value, dtype = self.xp.float32)
        return func