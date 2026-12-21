'''
test if each scenario output matches the baseline under the same conditions 

Fast check does some high-level filename/config checks
Long check runs sims against baselines and physics



'''

# imports (standard)
import os
import pytest
import json 
import numpy as np

# imports (custom)
from harness import BASE_CONFIG_PATH, BASELINE_DIR
from harness import build_config, load_scenarios, run_scenario
from physics_checks import check_physics

# load common and scenarios when imported
COMMON, SCENARIOS = load_scenarios()

# define tolerances thru env variable (e.g., MAS_REGRESSION_RTOL=1e-9 python -m pytest tests/regression) 
RTOL = float(os.environ.get("MAS_REGRESSION_RTOL", "0")) # relative, defaults 0 (perfect)
ATOL = float(os.environ.get("MAS_REGRESSION_ATOL", "0")) # absolute

# -----------------------------
# FAST CHECK - doesn't run sim
# -----------------------------

# catches typos... etc, before running a full sim
def check_keys(overrides, base, prefix=""):
    found = []
    for key, value in overrides.items():
        if key not in base:
            found.append(prefix + key)
        elif isinstance(value, dict) and isinstance(base[key], dict):
            found += check_keys(value, base[key], prefix + key + ".")
    return found 

# make one test per scenario name 
@pytest.mark.parametrize("name", SCENARIOS)
def test_names(name):
    with open(BASE_CONFIG_PATH) as f:
        base = json.load(f)

    # every overide must exist in the base config 
    bad = check_keys(SCENARIOS[name], base) + check_keys(COMMON, base)
    assert not bad, f"unknown config(s): {bad}"

    # 2d and 3d names must match their actual dimensions
    dimens = build_config(SCENARIOS[name], COMMON)['simulation']['dimens']
    assert name.endswith(f'_{dimens}d'), f'dimens: {dimens}, mismatch with config name'


# ---------------------------------------
# LONG CHECK - run sim against baselines
# ---------------------------------------

# compare two histories are within tolerances 
def compare_hists(new, old, rtol, atol):
    
    problems=[]

    # contain the same vars?
    if set(new) != set(old):
        problems.append(
            f"dataset contains extra vars={sorted(set(new) - set(old))} \n"
            f"dataset missing vars={sorted(set(old) - set(new))}"
            )

    # dig deeper and compare the actual data within each
    for key in sorted(set(new) & set(old)):

        # convert to arrays
        a, b = np.asarray(new[key]), np.asarray(old[key])

        # same shape?
        if a.shape != b.shape:
            problems.append(f"{key}: shape {a.shape} != baseline {b.shape}")
            continue

        # within tolerance?
        if rtol == 0 and atol == 0:
            same = np.array_equal(a, b, equal_nan=True)
        else:
            same = np.allclose(a, b, rtol=rtol, atol=atol, equal_nan=True)
        if not same:
            diff = np.abs(a.astype(float) - b.astype(float))            
            first = np.argwhere(diff > atol)[0]
            problems.append(
                f"{key}: max |diff| = {np.nanmax(diff):.3g}, "
                f"first difference at: {first.tolist()}"
                )
    
    return problems

@pytest.mark.parametrize("name", SCENARIOS)
def test_match(name):

    # pull out the scenario
    config = build_config(SCENARIOS[name], COMMON)
    new    = run_scenario(config)

    # i gots problems
    problems = []

    # run physics first 
    problems += check_physics(name, config, new)


    # then fail a missing baseline
    path = os.path.join(BASELINE_DIR, f"{name}.npz")

    if not os.path.exists(path):
        problems.append(
            f"no baseline for: {name} \n "
            f"create using: python tests/regression/make_baselines.py {name}"
            )

    else:
        # load the baseline
        with np.load(path) as f:
            old = {}
            for key in f.files:
                old[key] = f[key]

        # compare and report all differences
        problems += compare_hists(new, old, RTOL, ATOL)
    
    assert not problems, "\n".join(problems)

# check baselines match scenarios
def test_baselines_match_scenarios():
    baselines = {f[:-4] for f in os.listdir(BASELINE_DIR) if f.endswith('.npz')}
    assert baselines == set(SCENARIOS)

        

