# factory.py
from env_memory import GeometryDashMemoryEnv
from legacy3.env_vision import GeometryDashVisionEnv

def create_env(config):
    # Select backend based on config.
    if config["env_type"] == "memory":
        print("[System] Mode: direct memory read (TAS-level precision)")
        return GeometryDashMemoryEnv(config)
    
    elif config["env_type"] == "vision":
        print("[System] Mode: vision-only (human-level emulation)")
        return GeometryDashVisionEnv(config)
    
    else:
        raise ValueError("Unknown environment type")

# In training code:
# config = {"env_type": "memory", ...}  # Use this setting now.
# env = create_env(config)
# ... remaining code stays unchanged ...


