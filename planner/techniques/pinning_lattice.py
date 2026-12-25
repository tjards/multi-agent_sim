#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""

This module implements pinning control for flocking as a lattice

To do:
- RL-enabled, adjusting lattice scale to optimize on some user-defined objective
- Default objective to maximize k-connectivity

# Pinning control is structured as follows:
    u =     {cohesion_term + alignment_term} + obstacle_term + navigation term

Some related work:
    
    https://arxiv.org/pdf/1611.06485.pdf
    http://kth.diva-portal.org/smash/get/diva2:681041/FULLTEXT01.pdf
    https://ieeexplore-ieee-org.proxy.queensu.ca/stamp/stamp.jsp?tp=&arnumber=6762966
    https://ieeexplore-ieee-org.proxy.queensu.ca/document/9275901

Some default parameters:

    # learning parameters
    hetero_lattice      = 0     # support heterogeneous lattice size? 1 = yes (Consensus), 0 = no

    # future learning parameters default to zero for now
    #hetero_gradient     = 0     # (this doesn't work) supports heterogeneous potential functions

    # define the method for lattice formation
    flocking_method     = 'lennard_jones'
    #flocking_options   = ['default','morse','lennard_jones','gromacs_soft_core']   
    flocking_options    = ['default','lennard_jones'] # only saber works for hetero, need to feed a/b updates in for lenard
    
        # 'default'  = Olfati-saber flocking
        # 'morse'
        # 'lennard_jones'
        # 'gromacs_soft_core'
        # 'mixed' - randomly mix these

@author: tjards

Created on Tue Dec 20 13:32:11 2022

"""

#%% import stuff
# --------------

# default packages
import numpy as np

# custom packages
import config.config as cfg
from planner.techniques.utils.pinning_gradients_default import velocity_alignment as alignment_term
from planner.techniques.utils.pinning_gradients_default import navigation as navigation_term
from planner.techniques.utils.pinning_gradients_default import compute_cmd_b as obstacle_term
from planner.techniques.utils.pinning_gradients_default import gradient as cohesion_term_default
from planner.techniques.utils import pinning_gradients_others

#%% control systems functions
# -------------------------

from planner.base import BasePlanner
class Planner(BasePlanner):

    @staticmethod
    def build_learners(config, nAgents, rng):
        learners = {}
        pinning_config = config['planner']['techniques']['pinning_lattice']
        if pinning_config['hetero_lattice'] == 1:
            import learner.consensus_lattice as consensus_lattice
            learners['consensus_lattice'] = consensus_lattice.Consensuser(nAgents, 1, pinning_config['d_min'], pinning_config['d'], pinning_config['r_max'], rng)
        return learners

    def __init__(self, config, state=None, rng=None, learners=None):
        super().__init__(config, state, rng, learners)
  
        # extract pinning configs
        pinning_config =cfg.get_config(config, 'planner.techniques.pinning_lattice')
        self.hetero_lattice     = pinning_config.get('hetero_lattice', 0)
        self.flocking_method    = pinning_config.get('flocking_method', 'lennard_jones')
        self.r_max              = pinning_config.get('r_max', 13)
        self.d_min              = pinning_config.get('d_min', 5)
        self.d_init             = pinning_config.get('d', 7)
        self.d_prime            = pinning_config.get('d_prime_ratio', 0.6)*self.d_init            
        self.r_prime            = pinning_config.get('r_prime_ratio', 1.3)*self.d_prime

        # extract agent configs
        agents_config = cfg.get_config(config, 'agents')
        self.nAgents = agents_config.get('nAgents', None)

        # default gains
        self.c1_a    = pinning_config.get('c1_a', 1.0) # interaction gain, position
        self.c2_a    = pinning_config.get('c2_a', 2.0) # interaction gain, velocity
        self.c1_b    = pinning_config.get('c1_b', 0.0) # obstacle avoidance gain, position
        self.c2_b    = pinning_config.get('c2_b', 0.0) # obstacle avoidance gain, velocity
        self.c1_g    = pinning_config.get('c1_g', 2.0) # navigation gain, position
        self.c2_g    = pinning_config.get('c2_g', 4.472) # navigation gain, velocity
 
        # configure gradients for cohesion 
        flocking_options    = ['default','morse','lennard_jones','gromacs_soft_core']  # note: default is olfati-saber
        gradients_config    = pinning_config['gradients']     # parameters for the non-default cohesion functions
        gradient_funcs      = pinning_gradients_others.create_gradient_functions(gradients_config)
        self.cohesion_list  = {}
        self.cohesion_list['default']           = cohesion_term_default
        self.cohesion_list['morse']             = gradient_funcs['morse']
        self.cohesion_list['lennard_jones']     = gradient_funcs['lennard_jones']
        self.cohesion_list['gromacs_soft_core'] = gradient_funcs['gromacs_soft_core']

        # build out a random list of gradients (for mixed case)
        self.term_selected = None
        if self.flocking_method == 'mixed':
            #term_indices = np.random.randint(0, len(flocking_options), size=(1, self.nAgents))
            term_indices = self.rng.integers(0, len(flocking_options), size=(1, self.nAgents))
            self.term_selected = [flocking_options[i] for i in term_indices.flatten()]
            print(f"Mixed flocking assignments: {self.term_selected}")

        # graph parameters 
        self.sensor_range_matrix        = self.r_max * np.ones((self.nAgents, self.nAgents))
        self.connection_range_matrix    = self.d_init * np.ones((self.nAgents, self.nAgents))
        
    # form the lattice
    # -----------------
    def compute_cmd_a(self,states_q, states_p, targets, targets_v, k_node, headings):   
        
        # pull out the args 
        consensus_agent         = self.learners.get('consensus_lattice')
        directional             = self.directional_graph
        A                       = self.interaction_graph #= kwargs.get('A')
       
        # directional mode needs headings
        if directional and consensus_agent is not None:
            consensus_agent.headings = headings
        
        # ensure the parameters match the agents
        if consensus_agent is not None and consensus_agent.d_weighted.shape[1] != states_q.shape[1]:
            raise ValueError("Error! There are ", states_q.shape[1], 'agents, but ', consensus_agent.d_weighted.shape[1], 'lattice parameters')
        
        # initialize parameters
        if self.hetero_lattice == 1:
            d = consensus_agent.d_weighted[k_node, k_node]
        else:
            d = self.d_init
        
        u_int = np.zeros((3,states_q.shape[1]))     # interactions

        # search through each neighbour
        # -----------------------------

        for k_neigh in range(states_q.shape[1]):
            
            # except for itself:
            if k_node != k_neigh:
                            
                # pull the lattice parameter for this node/neighbour pair
                if self.hetero_lattice == 1:
                    d = consensus_agent.d_weighted[k_node, k_neigh]                     
                
                # check if the neighbour is in range
                # ---------------------------------
                
                # use adjacency matrix (based on graph)
                if A[k_node,k_neigh] == 0:
                    in_range = False
                else:
                    in_range = True 
                
                # if within range
                # ---------------
                if in_range:
                    
                    # compute cohesion
                    if self.flocking_method == 'mixed':
                        u_int[:,k_node] += self.cohesion_list[self.term_selected[k_node]](self.c1_a,states_q, k_node, k_neigh, self.r_max, d)                
                    else:
                        u_int[:,k_node] += self.cohesion_list[self.flocking_method](self.c1_a,states_q, k_node, k_neigh, self.r_max, d)

                    # compute alignment    
                    u_int[:,k_node] += alignment_term(self.c2_a, states_q, states_p, k_node, k_neigh, self.r_max, d)
                    
                    # seek consensus
                    if self.hetero_lattice == 1:
                        consensus_agent.update(k_node, k_neigh, states_q)   # update lattice via consensus
                        consensus_agent.prox_i[k_node, k_neigh] = 1         # annotate as in range     
                
                # if not in range 
                else:
                    if self.hetero_lattice == 1:
                        consensus_agent.prox_i[k_node, k_neigh] = 0         # annotate as not in range
            
        return u_int[:,k_node] 

    # avoid obstacles
    # ---------------
    def compute_cmd_b(self, states_q, states_p, obstacles, walls, k_node):
        
        u_obs           = np.zeros((3,states_q.shape[1]))     
        u_obs[:,k_node] = obstacle_term(self.c1_b, self.c2_b, states_q, states_p, obstacles, walls, k_node, self.d_prime, self.r_prime)
        
        return u_obs[:,k_node] 

    # track the target
    # -----------------
    def compute_cmd_g(self, states_q, states_p, targets, targets_v, k_node, pin_matrix):

        # initialize 
        u_nav           = np.zeros((3,states_q.shape[1]))  
        u_nav[:,k_node] = pin_matrix[k_node,k_node]*navigation_term(self.c1_g, self.c2_g, states_q, states_p, targets, targets_v, k_node)
    
        return u_nav[:,k_node]

    # lattice gets adjusted if learning 
    def adjust_lattice(self, lattice):
        if 'consensus_lattice' in self.learners:
            return self.learners['consensus_lattice'].d_weighted
        return lattice


    # consolidate control signals
    # ---------------------------
    def compute_cmd(self, index):

        states  = self.state          # all agents (sensed this step)
        targets = self.trajectory     # desired states, per agent

        # Extract from states
        states_q    = states[0:3, :]      # positions
        states_p    = states[3:6, :]      # velocities
        targets_q   = targets[0:3, :]    # target positions
        targets_v   = targets[3:6, :]    # target velocities
        obstacles   = self.obstacles
        walls       = self.walls
        k_node      = index
        directional = self.directional_graph
        headings    = self.headings
        
        # ensure there are heading available, if needed
        if directional and headings is None:
            headings = np.zeros((states_q.shape[1])).reshape(1,states_q.shape[1])
                    
        # initialize 
        cmd_i = np.zeros((3,states_q.shape[1]))
        
        u_int = self.compute_cmd_a(states_q, states_p, targets_q, targets_v, k_node, headings) # 0 is a placeholder for reward signal
        u_obs = self.compute_cmd_b(states_q, states_p, obstacles, walls, k_node)
        u_nav = self.compute_cmd_g(states_q, states_p, targets_q, targets_v, k_node, self.pin_assignments)
        
        cmd_i[:,k_node] = u_int + u_obs + u_nav
        
        return cmd_i[:,k_node] #, u_int, u_nav, u_obs

