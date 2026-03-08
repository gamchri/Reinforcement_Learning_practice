from __future__ import annotations

from abc import ABC
from dataclasses import dataclass
from typing import Generic

from rl.types import S,A,R
import rl.protocols.strategy as st
from rl.core.config import Configurable

@dataclass
class Agent(Configurable, Generic[S, A, R], ABC):

    policy : st.Policy[S, A]
    update : st.Update[S, A, R]


    def reset(self) -> None:
        pass
    