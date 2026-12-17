# runs a few tests on the config system, to make sure it doesn't break when we change it

# to run:
#   pytest tests/test_configs.py -v

# import stuff
#import json
import sys
import os
import pytest


# paths 
HERE           = os.path.dirname(os.path.abspath(__file__))   
ROOT           = os.path.join(HERE, '..', '..')               
CONFIG_PATH    = os.path.join(ROOT, 'config', 'config.json')
#ALLOWABLE_PATH = os.path.join(HERE, 'allowable_configs.json')  
#TYPE_MAP = {"str": str, "int": int, "float": (int, float), "bool": bool}


sys.path.insert(0, ROOT)             
from config.config import Config, load_config


# does it even load?
def test_load():
    config = Config(CONFIG_PATH)
    assert config is not None

# # are the configs from the allowed set? (accomplished in config now, delete later)
# def test_allowable_configs():
    
#     config      = Config(CONFIG_PATH)
#     with open(ALLOWABLE_PATH) as f:
#         allowable = json.load(f)

#     # pull the allowable configs (attribute, and the rules for it)
#     for attr, rules in allowable.items():

#         # get that attribute from the config
#         value = getattr(config, attr)

#         # check the type
#         expected_type = TYPE_MAP[rules["type"]]
#         assert isinstance(value, expected_type), f"'{attr}' expected {rules['type']}, got {type(value).__name__}"
        
#         # if it has other options, check those too
#         if "options" in rules:
#             assert value in rules["options"], f"'{attr}' value '{value}' is not in allowed options: {rules['options']}"

