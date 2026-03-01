from __future__ import annotations

from abc import ABC
from dataclasses import dataclass
from typing import Generic

from rl.types import S,A,R
import protocols.strategy as st
from core.config import Configurable


@dataclass
class Env(Configurable,Generic[S, A, R], ABC):

    transition: st.Transition[S, A, R]
    state: S
    initial_state: st.Initial_state[S]
    
    def reset(self) -> S:
        self.state = self.initial_state()
        return self.state

    def step(self, action : A) -> tuple[S, R, bool]:
        self.state, reward, done = self.transition(self.state, action)
        return self.state, reward, done