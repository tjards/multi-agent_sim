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