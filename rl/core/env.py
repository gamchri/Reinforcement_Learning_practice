from __future__ import annotations

from abc import ABC
from dataclasses import dataclass
from typing import Generic

from rl.types import S,A,R
import rl.protocols.strategy as st
from rl.core.config import Configurable


@dataclass
class Env(Configurable, Generic[S, A, R], ABC):

    state : S
    initial_state : st.InitialState[S]
    transition : st.Transition[S, A]
    reward : st.Reward[S, A, R]
    


    def reset(self) -> S:
        self.state = self.initial_state(self)
        return self.state

    def step(self, action : A) -> tuple[S, R, bool]:
        next_state = self.transition(self, self.state, action)
        reward_val = self.reward(self, self.state, next_state, action)
        self.state = next_state
        done = self.isDone(self.state, action, reward_val)
        return self.state, reward_val, done

    def isDone(self, state : S, action : A, reward : R) -> bool:
        return False