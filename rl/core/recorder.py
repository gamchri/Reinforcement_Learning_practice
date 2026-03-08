from __future__ import annotations

from abc import ABC

from rl.core.env import Env
from rl.core.agent import Agent
from rl.types import S, A, R

class Recorder(ABC):
    def __init__(self, Env : Env, Agent : Agent):
        self.Env = Env
        self.Agent = Agent

    def record(self, state : S, action : A, reward : R):
        pass

    def get(self) -> tuple:
        return ()