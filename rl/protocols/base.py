from __future__ import annotations

from typing import Protocol

from rl.types import S, A, R
import rl.protocols.strategy as st

# ---------- Env Protocol ----------

class EnvProtocol(Protocol):
    state : S
    initial_state : st.InitialState
    transition : st.Transition
    reward : st.Reward

    def reset(self) -> S | S: ...
    def step(self, action : A) -> tuple[S, R, bool]: ...


# ---------- Agent Protocol ----------

class AgentProtocol(Protocol):
    policy: st.Policy
    update: st.Update
    

    def reset(self) -> None: ...

class RecorderProtocol(Protocol):
    Env : EnvProtocol
    Agent : AgentProtocol

    def record(self, state : S, action : A, reward : R) -> None: ...
    def get(self) -> tuple: ...
