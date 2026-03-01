from __future__ import annotations

from typing import Protocol, Any

from rl.types import S, A, R
import strategy as st

# ---------- Env Protocol ----------

class EnvProtocol(Protocol):
    state: S

    def reset(self) -> S | None: ...
    def step(self, action : A) -> tuple[S, R, bool]: ...


# ---------- Agent Protocol ----------

class AgentProtocol(Protocol):
    update: st.Update
    policy: st.Policy

    def reset(self) -> None: ...

