from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Protocol, TypeVar, Generic, override

from rl.core.env import Env
import rl.protocols.strategy as st
from rl.types import S, A, R

Answer=TypeVar("Answer")

class InitialAnswer(Protocol[Answer]):
    def __call__(self, num_actions : int) -> Answer:...

@dataclass
class BanditEnv(Env, Generic[Answer, S, A, R]):

    state : None = field(init = False)
    initial_state : st.InitialState = field(init = False, default = staticmethod(lambda self : None))

    initial_answer : InitialAnswer[Answer]
    steps : int = 1000
    
    @override
    def reset(self):
        super().reset()
        self.state = None
        self.step_count = 0
        self.answers = self.initial_answer(self)
        self.answers_shape = self.answers.shape
        self.answers_row_shape = self.xp.arange(self.cfg.num_cases)
        self.optimals = self.xp.argmax(self.answers, axis = 1) # 최댓값
        return self.state
    
    @override
    def step(self, action : A):
        self.step_count+=1
        return super().step(action)

    @override
    def isDone(self, state : S, action : A, reward : R):
        return self.step_count >= self.steps

    @staticmethod
    def answer_Gauss(loc : float, scale : float):
        def func(self):
            return self.xp.random.normal(loc, scale, (self.cfg.num_cases, self.cfg.num_actions))
        return func


    @staticmethod
    def transition_AnswerNoise(loc : float, scale : float) -> Callable[[BanditEnv, S, A], S]:
        def func(self, state : S, action : A):
            self.answers+=self.xp.random.normal(loc, scale, self.answers_shape)
            self.optimals=self.xp.argmax(self.answers, axis=1)
            return state
        return func
    
    @staticmethod
    def transition_None():
        def func(self, state : S, action : A):
            return state
        return func


    @staticmethod
    def reward_Dist(scale : float):
        def func(self, state : S, next_state : S, action : A):
            
            answer_action=self.answers[self.answers_row_shape, action]
            reward=self.xp.random.normal(answer_action, scale)
            return reward
        return func

    

