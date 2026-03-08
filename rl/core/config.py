from __future__ import annotations
from dataclasses import dataclass

@dataclass
class Config:

    num_actions : int
    num_cases : int
    backend : str | None = None  # "cpu" | "gpu" | None



class Configurable:

    def set_config(self, cfg: Config):
        if cfg.backend is None:
            cfg.backend = "gpu" if cfg.num_cases > 1 else "cpu"
        
        if cfg.backend == "gpu":
            import cupy as xp
        else:
            import numpy as xp
        self.xp = xp
        self.cfg = cfg
    