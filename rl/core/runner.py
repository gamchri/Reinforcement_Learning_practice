from __future__ import annotations


from rl.core.config import Config,Configurable
from rl.protocols.base import EnvProtocol, AgentProtocol, RecorderProtocol


class Runner(Configurable):

    def __init__(self,
            num_actions : int,
            num_steps : int,
            num_cases : int,
            backend : str | None = None):
        self.set_config(Config(num_actions, num_cases,backend))
        
        self.num_steps = num_steps
        self.Env = None
        self.Agent = None
    

    def init_Env(self, Env : EnvProtocol):
        if isinstance(Env, type):
            raise ValueError('Please give a instance')
        self.Env = Env
        self.Env.set_config(self.cfg)
        

    def init_Agent(self, Agent : AgentProtocol):
        if isinstance(Agent, type):
            raise ValueError('Please give a instance')
        self.Agent = Agent
        self.Agent.set_config(self.cfg)
        
    def reset(self):
        if self.Env is not None:
            self.Env.reset()
        if self.Agent is not None:
            self.Agent.reset()

    def _check(self):
        if self.Env is None or self.Agent is None:
            raise RuntimeError('Please make the Env and Agent')
        
    
    def run(self, recorder_cls : RecorderProtocol | None = None):
        self._check()

        recorder = None
        if recorder_cls is not None:
            if not isinstance(recorder_cls, type):
                raise ValueError('Please give a class')
            recorder = recorder_cls(self.Env, self.Agent)
        

        state = self.Env.reset()
        self.Agent.reset()
        
        done = False

        while not done:
            action = self.Agent.policy(self.Agent, self.Env.state)

            next_state, reward, done = self.Env.step(action)

            self.Agent.update(self.Agent, state, action, reward, next_state, done)
            state = next_state

            if recorder:
                recorder.record(state, action, reward)
        
        if recorder:
            return recorder.get()
        else:
            return

        