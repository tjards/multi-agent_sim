'''
Runs a scenario in isolation and returns history
'''

# imports (standard)
import os
import copy 
import json
import sys
import numpy as np

# locations 
HERE                = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT           = os.path.abspath(os.path.join(HERE, "..", ".."))
BASE_CONFIG_PATH    = os.path.join(HERE, "base_config.json")
BASELINE_DIR        = os.path.join(HERE, "baselines")  
SCENARIOS_PATH      = os.path.join(HERE, "scenarios.json") 

# ----------------------
# configs 
# ----------------------

# load common and scenarios
def load_scenarios(path = SCENARIOS_PATH):
    with open(path) as f:
        spec = json.load(f)
    # pull the common stuff
    common_dict = spec["common"]
    # pull the specific scenarios
    scenarios_dict = {}
    for name, s in spec["scenarios"].items():
        scenarios_dict[name] = s["overrides"] 
    # return both 
    return common_dict, scenarios_dict 

# return a copy of base with merged overrides
def deep_merge(base, overrides):
    out = copy.deepcopy(base)
    for key, value in overrides.items():
        # recursive
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = deep_merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out 

# base + common + overrides
def build_config(overrides, common):
    with open(BASE_CONFIG_PATH) as f:
        base = json.load(f)
    return deep_merge(deep_merge(base, common), overrides)


# ----------------------
# run scenario
# ----------------------

# make the simulator importable 
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

def run_scenario(config, timeout=None):

    from config.config import Config   
    import main                        

    # TEMP, fix later: the quadcopter controller (agents/quadcopter_module/ctrl.py)
    # changes its module-level gains when controllers are created. Reloading restores the fresh-module state each run starts from.
    import importlib
    import agents.quadcopter_module.ctrl as quad_ctrl
    importlib.reload(quad_ctrl)

    Database, _ = main.simulate(Config(data=config))
    return {key: np.asarray(value) for key, value in vars(Database).items()}
