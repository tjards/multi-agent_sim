
# imports (standard)
import json
import os

# paths
CONFIG_DIR      = os.path.dirname(os.path.abspath(__file__))
SCHEMA_PATH     = os.path.join(CONFIG_DIR, 'schema.json') 
PROFILE_DIR     = os.path.join(CONFIG_DIR, 'profiles')
CONFIGS_DIR     = os.path.join(CONFIG_DIR, 'configs')
PROJECT_PATH    = os.path.join(CONFIG_DIR, 'project.json')

# keys for profiles
# ------------------

# arranged in folder as: "configs/<key>/<name>.json"
SECTION_KEYS   = ['simulation', 'agents', 'targets', 'obstacles', 'orchestrator', 'data']  
TECHNIQUE_KEYS = {'strategy': 'strategy', 'obstacle_avoidance': 'obstacle_avoidance_strategy'}             
VISUAL_KEYS    = ['plots', 'animation'] 
OPTIONAL_KEYS  = ['description'] 


# load configs from JSON file
def load_config(config_path):
  
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Config file(s) not found at {config_path}")
  
    with open(config_path, 'r') as f:
        config = json.load(f)

    return config

# load the planner configs (if it is allowed in the schema)
def load_planner_class(strategy):
    if strategy not in load_config(SCHEMA_PATH)['values']['strategy']['options']:
        return None
    import importlib
    return importlib.import_module(f'planner.techniques.{strategy}').Planner


# get configs 
def get_config(configs, path):

    # split up the path (form: 'section.subsection.subsubsection = value')
    keys = path.split('.')
    value = configs

    # move through the nested dicts to get the end value
    for key in keys:
        value = value[key]

    return value

# for pulling profiles
# --------------------

# return available json files in a folder
def available(folder):
    avails = []
    for f in os.listdir(folder):
        if f.endswith('.json'):
            avails.append(f[:-5])
    return sorted(avails)

# return a named config
def load_fragment(folder, name):
    path = os.path.join(CONFIGS_DIR, folder, f"{name}.json")
    if not os.path.exists(path):
        raise FileNotFoundError(f"no {folder} config named '{name}' "
                                f"(available: {available(os.path.join(CONFIGS_DIR, folder))})")   
    return load_config(path)
    
# load profile 
# ------------
def load_profile(name):

    path = os.path.join(PROFILE_DIR, f"{name}.json")
    if not os.path.exists(path):
        raise FileNotFoundError(f"no profile named '{name}' (available: {available(PROFILE_DIR)})")
    profile = load_config(path)

    # check the keys
    required = SECTION_KEYS + list(TECHNIQUE_KEYS) + VISUAL_KEYS
    unknown  = [key for key in profile if key not in required + OPTIONAL_KEYS]
    missing  = [key for key in required if key not in profile]
    if unknown or missing:
        raise ValueError(f"profile '{name}': keys {unknown} unknown, keys {missing} missing.")

    # initialize data
    data = {}
    
    # add project info
    data['project'] = load_config(PROJECT_PATH)
    
    # add sections
    for key in SECTION_KEYS:
        data[key] = load_fragment(key, profile[key])
    
    # add techiqaues
    techniques  = {}
    requires    = load_config(SCHEMA_PATH)['requires']
    names       = [profile['strategy'], profile['obstacle_avoidance']] + requires.get(profile['strategy'], [])
    for technique in names:
        if technique not in techniques:                 
            techniques[technique] = load_fragment('techniques', technique)
    data['planner'] = {'techniques': techniques}

    # add strategy (bit on an old artifact, 'strategy' and 'obstacle_avoidance_strategy' used to be defined in 'simulation', before I made profiles)
    for key, sim_key in TECHNIQUE_KEYS.items():
        if sim_key in data['simulation']:
            # shouldn't be set in simulation anymore (protect from old configs)
            raise ValueError(f"configs/simulation/{profile['simulation']}.json must not set '{sim_key}' "
                             f"(set in profile with '{key}')")
        data['simulation'][sim_key] = profile[key]

    # add visualization stuff (plots, animations)
    data['visualization'] = {
        'plot_results':    profile['plots'] is not None,
        'animate_results': profile['animation'] is not None,
    }
    for key in VISUAL_KEYS:
        if profile[key] is not None:
            data['visualization'][key] = load_fragment(key, profile[key])


    # some techniques may call learning 
    data['learner'] = {}
    method = techniques[profile['strategy']].get('learning')
    if method is not None:
        data['learner'][method] = load_fragment('learner', method)

    return data 


# used to check types in the scheme (note: in python, bool is a type of int, hence the extra checks after and below)
TYPE_CHECKS = {
    "str":  lambda v: isinstance(v, str),
    "int":      lambda v: isinstance(v, int)            and not isinstance(v, bool),
    "float":    lambda v: isinstance(v, (int, float))   and not isinstance(v, bool),
    "bool": lambda v: isinstance(v, bool),
}


def validate_configs(config):

    schema      = load_config(SCHEMA_PATH)
    problems    = [] # stores

    # types and options allowed in schema
    # ----------------------------------

    # for each value in the schema 
    for key, rules in schema['values'].items():
        # flag if there's no key
        if not hasattr(config, key):
            problems.append(f"key '{key}' missing")
            continue
        # pull the attribute out 
        value = getattr(config, key)
        # check the types
        if not TYPE_CHECKS[rules['type']](value):
            problems.append(f"key '{key}' should be {rules['type']}, but found {value!r}") # r returns the exact value
        # and check the options (e.g., valid planner name,... etc)
        elif 'options' in rules and value not in rules['options']:
            problems.append(f"key '{key}' option {value!r} not allowed, choose from: {rules['options']}")

    # techniques and their dependencies
    # ---------------------------------

    # pull the configs 
    techniques  = config._data.get('planner', {}).get('techniques', {})
    strategy    = getattr(config, 'strategy', None)
    dimens      = getattr(config, 'dimens', None)

    # pull the dependencies 
    needs      = [strategy]                                                # the planner strategy 
    needs      += [getattr(config, 'obstacle_avoidance_strategy', None)]   # the obstacle avoidance strategy 
    needs      += schema['requires'].get(strategy, [])                     # any other explicit requirements 

    # now check them
    for need in needs:
        if need is not None and need not in techniques:
            problems.append(f"strategy {strategy} needs technique '{need}', add to profile")

    # lemniscates is special 
    if strategy == 'lemniscates':
        if dimens == 2:         
            problems.append("lemniscate trajectories not supported in 2D, as its a 3D structure")
        lem_learn = techniques.get('lemniscates', {}).get('learning')
        # if its anything but None
        if lem_learn is not None:
            # check it is set to supported type (CALA)
            if lem_learn != 'CALA':
                problems.append(f"lemniscates learning set to {lem_learn}, only CALA supported")
            # then check CALA is loaded
            elif 'CALA' not in config._data.get('learner', {}):
                problems.append('lemniscates learning requires CALA, add to profile')

    # other unsupported config combos
    if dimens == 2 and strategy == 'malicious_agent':
        problems.append("malicious agent not adapted for 2D (yet)")

    if problems:
        raise ValueError("invalid config(s): \n  " + "\n  ".join(problems))



# immutable class used to store high level configuration parameters
class Config:
    
    # define which top-level sections to auto-extract
    HYPER_CONFIGS = ['simulation', 'agents', 'orchestrator', 'data', 'visualization']
    
    def __init__(self, config_path=None, data=None):
        if data is None:
            data = load_config(config_path)

        object.__setattr__(self, '_data', data)
        object.__setattr__(self, 'config_path', config_path)
        
        try:
            # auto-extract all params from specified sections
            for section in self.HYPER_CONFIGS:
                self._extract_section(data[section])
                
        except KeyError as e:
            raise ValueError(f"Missing required HYPER CONFIG section: {e}")
        
        validate_configs(self)
    
    def _extract_section(self, section_data, prefix=''):

        # recursively extract section(s) data
        for key, value in section_data.items():
            
            # to enforce immutability, 
            if isinstance(value, dict):

                # skip any nested sections (like, dicts within root json sections)
                continue
                # self._extract_section(value, f"{prefix}_{key}" if prefix else key)
            
            else:
                # set scalar value as attribute
                object.__setattr__(self, key, value)
    
    def get_technique(self, technique_name):
        return get_config(self._data, f'planner.techniques.{technique_name}')
    
    def get_learner(self, learner_name):
        return get_config(self._data, f'learner.{learner_name}')
    
    # don't allow setting of attributes
    def __setattr__(self, name, value):
        raise AttributeError(f"Config object is immutable. Cannot set {name}")
    
    # don't allow deletion of attributes
    def __delattr__(self, name):
        raise AttributeError(f"Config object is immutable. Cannot delete {name}")
    