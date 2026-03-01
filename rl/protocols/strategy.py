from __future__ import annotations

from typing import Protocol

from rl.types import S, A, R

# ---------- Env  Strategy Protocol ----------

class Transition(Protocol[S, A, R]):
    def __call__(self, state : S, action : A) -> tuple[S, R, bool]: ...

class Initial_state(Protocol[S]):
    def __call__(self) -> S:...


# ---------- Agent Strategy Protocol ----------

class Policy(Protocol[S, A]):
    def __call__(self, state: S) -> A: ...

class Update(Protocol[S, A, R]):
    def __call__(
        self,
        state: S,
        action: A,
        reward: R,
        next_state: S,
        done: bool
    ) -> None: ...