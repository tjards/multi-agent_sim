#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue May 27 16:46:53 2025

@author: tjards

Coordinates all learning modules. Like orchestrator does for control.


"""

# imports (standard)
import numpy as np


def initialize(Agents, tactic_type, Ts, config):
    
    Learners = {}
    
    # learning specific to lemniscates
    if tactic_type == 'lemniscates':
        planner_configs = config.get('planner', {})
        lemni_config = planner_configs.get('techniques', {}).get('lemniscates', {})
        if lemni_config.get('learning') == 'CALA':
            import learner.CALA_control as lemni_CALA
            lemni_CALA_xz = lemni_CALA.CALA(config)
            Learners['lemni_CALA_xz'] = lemni_CALA_xz

    # learning specific to pinning lattice
    if tactic_type == 'pinning_lattice':

        # pull out configs 
        planner_configs = config['planner']['techniques']['pinning_lattice']
        lattice_consensus = planner_configs['hetero_lattice']

        if lattice_consensus == 1:
            import learner.consensus_lattice as consensus_lattice

            Consensuser = consensus_lattice.Consensuser(Agents.nAgents, 1, planner_configs['d_min'], planner_configs['d'], planner_configs['r_max'])
            Learners['consensus_lattice'] = Consensuser
            
    return Learners
        
def update_args(Agents, Controller, tactic_type, kwargs):
    
    # we'll need the record of lemni parameters  
    if tactic_type == 'lemniscates':
        
        # new bidrirectional controller
        if 'lemni_CALA_xz' in Controller.Learners:
            
            # CASE 2: bidirectional
            kwargs['lemni_learn_actions'] = {
                'xz': Controller.Learners['lemni_CALA_xz'].action_set,
                }
        else:
            kwargs['lemni_learn_actions'] = {
               'xz': np.zeros((2*Agents.state.shape[1]))
               }
            
    return kwargs 
      
def pinning_update_args(Controller, kwargs_pinning):
    
    # learning stuff (if applicable)
    if 'consensus_lattice' in Controller.Learners:
        kwargs_pinning['consensus_lattice'] = Controller.Learners['consensus_lattice']
        if 'learning_lattice' in Controller.Learners:
            kwargs_pinning['learning_lattice'] = Controller.Learners['learning_lattice']
            
    return kwargs_pinning

def pinning_update_lattice(Controller):
    
    # update the lattice parameters (note: plots relies on this)
    if 'consensus_lattice' in Controller.Learners:
        Controller.lattice = Controller.Learners['consensus_lattice'].d_weighted
            
def lemniscate_update(Controller, state, targets, k_node, **kwargs_cmd):

    if 'lemni_CALA_xz' in Controller.Learners:
    
        Controller.Learners['lemni_CALA_xz'].learn_lemni(
            state=k_node,
            state_array=state,
            centroid=kwargs_cmd['centroid'],
            focal=targets[0:3,k_node],
            target=kwargs_cmd['obstacles_plus'],
            neighbours=kwargs_cmd['sorted_neighs'],
            mode = 'xz',
            allow_ext_reward = False, 
            ext_reward = 0
            )






