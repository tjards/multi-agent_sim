# base class for planners

'''
Common attributes:

    states and targets: all agents, in format: 
    [   x0, ..., xn-1,
        y0, ..., yn-1,
        z0, ..., zn-1,
        vx0, ..., vxn-1,
        vy0, ..., vyn-1,
        vz0, ..., vzn-1     
    ] 

    obstacles:
    [
        x0, ..., xn-1,
        y0, ..., yn-1,
        z0, ..., zn-1,    
        r0, ..., rn-1    radius   
    ]
'''

# I want to enforce certain things 
from abc import ABC, abstractmethod
import numpy as np
import config.config as cfg

class BasePlanner(ABC):

    # =================== #
    # BASE PARAMETERS     #
    # =================== #

    # does the algorithm require use of a separate obs avoidance technique?
    uses_obstacle_avoidance = False
    # add the target to the obstacle list?
    target_as_obstacle      = False
    # name to show in plots and animations (None defaults to the filename)
    label                   = None
    # supported dimensions (2D, 3D, or both)
    supported_dimens        = (2, 3)
    # requirements (i.e., other things that should be in configs/techniques/...)
    requires                = []
    
    def __init__(self, config, state=None, rng=None, learners=None):

        '''
        TEMPLATE:
            class Planner(BasePlanner):
            
                # define base parameters, if different from above 
                label                   = <my unique label>

                # constructor must be exactly
                def __init__(self, config_data, state=None, rng=None, learners=None):
                    super().__init__(config_data, state, rng, learners)

                    # then pull out your configs 
                    <name>_config = cfg.get_config(config_data, 'planner.techniques.<name>')

                    # then whatever custom things you want to initialize 

        '''

        self.Ts = None # sample rate (will be set by controller)
        self.config = config 
        self.rng = rng
        self.learners = learners if learners is not None else {} 

        nAgents = cfg.get_config(config, 'agents.nAgents')

        # interactions
        self.sensor_range_matrix    = 0* np.ones((nAgents, nAgents)) # matrix representing range at which neighbours can sense: currently, "r_matrix"
        self.interaction_graph      = None # Graph representation for the purpose of interactions: currently, "A"
        self.directional_graph      = False
        
        # connections 
        self.connection_range_matrix    = 0 * np.ones((nAgents, nAgents)) # matrix representing range at which neighbours are connected (could be same as sensor range, but not necessarily): currently, "lattice"
        self.connection_graph           = None # Graph representation for the purpose of connections: currently, "A_connectivity"
        
        # set the default graphs (if not updated by specific planner)
        A_default = np.ones((nAgents, nAgents)) - np.eye(nAgents) 
        self.update_graphs(A_default, A_default)

        # pins (default no pins)
        self.pin_assignments            = np.zeros((nAgents,nAgents))

        # what the planner sees at each step (using sense)
        self.state          = state # [x, y, z, vx, vy, vz] for all nAgents
        self.headings       = None # targets (per agent)
        self.targets        = None
        self.trajectory     = None
        self.centroid       = None # center of swarm
        self.obstacles      = None 
        self.walls          = None # mainly used for quadcopter (note: we should generalize this w/velo)

    # =================== #
    # ENVIRONMENT METHODS #
    # =================== #

    # assumes full-state feedback, but you can change that in here
    def sense(self, state, targets, trajectory, centroid, obstacles, walls, headings=None):

        self.state      = state
        self.targets    = targets
        self.trajectory = trajectory
        self.centroid   = centroid
        self.obstacles  = obstacles
        self.walls      = walls
        self.headings   = headings

    # ================= #
    # MANDATORY METHODS #
    # ================= #

    # this is the only method you have to define yourself
    @abstractmethod
    def compute_cmd(self, index):
        """
        Compute control command for an agent
        Note that states... etc are all self.vars (above) in the planner
        Args:
            index: Agent index to compute command for 
        
        This is where you add your unique logic 

        It may be useful to separate trajectory generation (below) 
        from control (here) but this is not required.
        
        """
        pass

    # ================ #
    # OPTIONAL METHODS #
    # ================ #

    # each can build its own learners
    @staticmethod
    def build_learners(config, nAgents, rng):
        return {}

    # check own config rules
    @staticmethod
    def check_config(config):
        return []

    # we can differentiate between updating the trajectory (states) and producing commands (accelerations)
    def update_trajectory(self, Trajectory, state, targets, t, i):

        # defaults to just copy targets, but can be overridden by other planners
        Trajectory.trajectory = targets.copy() 

        #example: encirclement/lemni adjust the trajectory first, then compute_cmd

    # update the interaction and connection graphs (if required)
    def update_graphs(self, A_interaction, A_connectivity):

        self.interaction_graph = A_interaction
        self.connection_graph = A_connectivity

    # update the learners
    def learn(self, k_node):

        pass

    # change the lattice (ranges of connections)
    def adjust_lattice(self, lattice):
        
        return lattice

    # generic function for adjusting roles of agents (nominally, if other than pins)
    def adjust_roles(self, roles):

        return roles

    # update the pin assignments (if required)
    def update_pins(self, pin_matrix):

        self.pin_assignments = pin_matrix

    # return planner-specific parameters (if required)
    def get_params(self):

        return None





   


