from __future__ import annotations
from core.config import Config,Configurable
from protocols.base import EnvProtocol, AgentProtocol

class Runner(Configurable):

    def __init__(self,
            num_actions : int,
            num_steps : int,
            num_cases : int,
            backend : str | None = None):
        self.set_config(Config(num_actions, num_cases,backend))
        
        self.num_steps = num_steps
    

    def init_env(self, Env : EnvProtocol):
        self.Env = Env
        self.Env.set_config(self.cfg)
        

    def init_agent(self, Agent : AgentProtocol):
        self.Agent = Agent
        self.Agent.set_config(self.cfg)
        
    
    def run(self):
        state=self.Env.reset()
        self.Agent.reset()
        while not done:
            action = self.Agent.policy(self.Env.state)

            next_state, reward, done = self.Env.step(action)
            self.Agent.update(state, action, reward, next_state, done)
            
            state=next_state
        