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

    # does the algorithm require use of a separate obs avoidance technique?
    uses_obstacle_avoidance = False
    # add the target to the obstacle list?
    target_as_obstacle      = False
    
    def __init__(self, config, **kwargs):

        '''
        Initialize base planner
        subclasses MUST call super().__init__(config, **kwargs). Example:

            class CustomPlanner(BasePlanner):
                def __init__(self, config, **kwargs):
                    super().__init__(config, **kwargs)  # initializes base planner attributes
                    self.custom_parameter = kwargs.get('custom_parameter')

        '''

        # number of agents
        self.config = config 
        self.Ts = None # sample rate (will be set by controller)
        self.rng = kwargs.get('rng')
        nAgents = cfg.get_config(config, 'agents.nAgents')
        self.learners = kwargs.get('learners', {})     

        # interactions
        self.sensor_range_matrix    = 0* np.ones((nAgents, nAgents)) # matrix representing range at which neighbours can sense: currently, "r_matrix"
        self.interaction_graph      = None # Graph representation for the purpose of interactions: currently, "A"

        # connections 
        self.connection_range_matrix    = 0 * np.ones((nAgents, nAgents)) # matrix representing range at which neighbours are connected (could be same as sensor range, but not necessarily): currently, "lattice"
        self.connection_graph           = None # Graph representation for the purpose of connections: currently, "A_connectivity"
        
        # set the default graphs (if not updated by specific planner)
        A_default = np.ones((nAgents, nAgents)) - np.eye(nAgents) 
        self.update_graphs(A_default, A_default, **kwargs)

        # pins (default no pins)
        self.pin_assignments            = np.zeros((nAgents,nAgents))

        # what the planner sees at each step (using sense)
        self.state          = None # [x, y, z, vx, vy, vz] for all nAgents
        self.headings       = None # targets (per agent)
        self.targets        = None
        self.trajectory     = None
        self.centroid       = None # center of swarm
        self.obstacles      = None 
        self.walls          = None # mainly used for quadcopter (note: we should generalize this w/velo)

    # =================== #
    # ENVIRONMENT METHODS #
    # =================== #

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

    @abstractmethod
    def compute_cmd(self, states, targets, index, **kwargs):
        """
        Compute control command for an agent
        Args:
            states: Agents position/velocity 
            targets: Targets positions/velocities (per agent)
            index: Agent index to compute command for 
            **kwargs: Strategy-specific parameters (e.g., obstacle, centroid, trajectory, walls, etc.)
        """
        pass

    # ================ #
    # OPTIONAL METHODS #
    # ================ #

    # each can build its own learners
    @staticmethod
    def build_learners(config, nAgents, rng):
        return {}

    # update learning (if required)
    def update_learning(self, **kwargs):
        pass

    # we can differentiate between updating the trajectory (states) and producing commands (accelerations)
    def update_trajectory(self, Trajectory, targets, **kwargs):

        '''
         Currently in trajectory.py, but, given dependencies, it might make more sense to have it here
        '''

        # defaults to just copy targets, but can be overridden by other planners
        Trajectory.trajectory = targets.copy() 

        #example: encirclement/lemni also adjusts trajectory.lemni and trajectory.sorted_neighs


    # update the interaction and connection graphs (if required)
    def update_graphs(self, A_interaction, A_connectivity, **kwargs):

        self.interaction_graph = A_interaction
        self.connection_graph = A_connectivity

    # generic function for adjusting roles of agents (nominally, if other than pins)
    def adjust_roles(self, roles):

        return roles

    # update the pin assignments (if required)
    def update_pins(self, pin_matrix, **kwargs):

        self.pin_assignments = pin_matrix

    # return planner-specific parameters (if required)
    def get_params(self):

        return None





   


