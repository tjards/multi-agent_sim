# checks the profile/config system: every profile loads and is valid, rejects bad

# to run:
#   pytest tests/configs -v

# imports (standard)
import os
import sys
import pytest

# paths
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, '..', '..')               # step up

sys.path.insert(0, ROOT)
from config.config import Config, load_profile, available, PROFILE_DIR
PROFILES = available(PROFILE_DIR)

# does every profile assemble and pass validation
@pytest.mark.parametrize("name", PROFILES)
def test_profile_loads(name):
    config = Config(data=load_profile(name))
    assert config.strategy is not None

# report profiles that dont exist 
def test_rejects_unknown_profile():
    with pytest.raises(FileNotFoundError, match="available"):
        load_profile('no_such_profile')

# make sure bad values are rejected 
def test_rejects_bad_value():
    data = load_profile('default')
    data['simulation']['dimens'] = 4                # bad value
    with pytest.raises(ValueError, match="dimens"):
        Config(data=data)

# make sure a missing technique is caught 
def test_rejects_missing_technique():
    data = load_profile('default')
    del data['planner']['techniques']['flocking_saber']
    with pytest.raises(ValueError, match="flocking_saber"):
        Config(data=data)


# techniques reject unsupported dimension
@pytest.mark.parametrize("strategy", ['lemniscates', 'malicious_agent'])
def test_rejects_unsupported_dimens(strategy):
    data = load_profile('default')
    data['simulation']['strategy'] = strategy
    data['simulation']['dimens'] = 2
    data['planner']['techniques'][strategy] = {}
    data['planner']['techniques']['encirclement'] = {}
    with pytest.raises(ValueError, match="dimensions supported"):
        Config(data=data)

# techniques own rules are checked 
def test_rejects_technique_rule():
    data = load_profile('default')
    data['simulation']['strategy'] = 'lemniscates'
    data['simulation']['dimens'] = 3
    data['planner']['techniques']['lemniscates'] = {'learning': 'Q'}
    data['planner']['techniques']['encirclement'] = {}
    with pytest.raises(ValueError, match="only CALA supported"):
        Config(data=data)

# ensure None/null for plots and animation reflected in config 
def test_null_visualization(tmp_path, monkeypatch):
    import json
    import config.config as cfg
    profile = cfg.load_config(os.path.join(PROFILE_DIR, 'default.json'))
    profile['plots']     = None
    profile['animation'] = None
    # temp file
    (tmp_path / 'no_visuals.json').write_text(json.dumps(profile))     
    # look for profiles 
    monkeypatch.setattr(cfg, 'PROFILE_DIR', str(tmp_path))           
    config = Config(data=cfg.load_profile('no_visuals'))
    assert config.plot_results is False
    assert config.animate_results is False