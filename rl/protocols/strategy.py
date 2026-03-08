from __future__ import annotations

from typing import Protocol

from rl.types import S, A, R

# ---------- Env  Strategy Protocol ----------

class Reward(Protocol):
    def __call__(self, state : S, next_state : S, action : A) -> R: ...

class Transition(Protocol):
    def __call__(self, state : S, action : A) -> S: ...

class InitialState(Protocol):
    def __call__(self) -> S:...


# ---------- Agent Strategy Protocol ----------

class Policy(Protocol):
    def __call__(self, state: S) -> A: ...

class Update(Protocol):
    def __call__(
        self,
        state: S,
        action: A,
        reward: R,
        next_state: S,
        done: bool
    ) -> None: ...