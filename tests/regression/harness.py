'''
Runs a scenario in isolation and returns history
'''

# imports (standard)
import os
import copy 
import json
import tempfile 
import sys
import subprocess
import h5py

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
# helpers (likely to be slimmed later)
# ---------------------

# creates the folder layout 
def _prepare_wdir(wdir, config):
    # [dev]: only needed because sim hard codes rel paths, cleanup later 
    hardcoded_paths = ["config", "data/data", "visualization/plots", "visualization/animations"]
    for sdir in hardcoded_paths:
        os.makedirs(os.path.join(wdir, sdir), exist_ok=True)
    with open(os.path.join(wdir, 'config', 'config.json'), 'w') as f:
        json.dump(config, f, indent = 2)

# runs the sim process in the (temp) working directory
def _run_sim_process(wdir, timeout):
    # [dev]: replace with a direct in-process call once config is passed explicitly

    # copy env variables, dont write junk, don't open plots
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", MPLBACKEND="Agg")

    # code for the terminal 
    code = f"import sys; sys.path.insert(0, {REPO_ROOT!r}); import main; main.run_simulation()"
    proc = subprocess.run(
        [sys.executable, "-c", code],   # same venv 
        cwd=wdir,                       # child's working folder 
        env=env,                        # env varibables 
        capture_output=True,           # collect stdout/stderr, not print
        text=True,                     # ...as strings
        timeout=timeout,               # avoids infinite loops
    )

    # 0 is sucesss, else it crashed
    if proc.returncode != 0:
        raise RuntimeError(f"Simulation failed:\n{proc.stderr[-3000:]}")

# read stuff 
def _read_history(data_path):
    with h5py.File(data_path, "r") as f:
        return {key: f["History"][key][()] for key in f["History"]}


# ----------------------
# run the scenario 
# ---------------------
def run_scenario(config, timeout = 300):

    # start a temp folder to hold scenarios, deletes after
    with tempfile.TemporaryDirectory(prefix = 'mas_run_') as wdir:

        # make the dir
        _prepare_wdir(wdir, config)
        
        # run the scenario
        _run_sim_process(wdir, timeout)

        # read the data 
        data_path = os.path.join(wdir, config["data"]["data_dir"], config["data"]["data_file"])
        data = _read_history(data_path)

        return data 





