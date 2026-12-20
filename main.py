#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""

See README.md for details of this project
See ./docs/devnotes.md for ongoing development notes

Created on Tue Dec 22 11:48:18 2020

@author: tjards

"""

#%% Import stuff
# --------------

# official packages 
import numpy as np
import matplotlib.pyplot as plt
plt.style.use('default')
import json
import h5py
import os
from datetime import datetime
import random

# custom packages
import config.config as cfg

# options 
#plt.style.use('dark_background')
#plt.style.use('classic')
#plt.style.available
#plt.style.use('Solarize_Light2')

# the main guts (physics, controllers, ... etc)
# ---------------------------------------------
def simulate(config):

    # reproducibility
    np.random.seed(config.random_seed)
    random.seed(config.random_seed)

    #%% build the system
    # ------------------
    import orchestrator
    import learner.conductor
    #import planner.trajectory

    Agents, Targets, Trajectory, Obstacles, Learners = orchestrator.build_system(config)    # primary components 
    Controller = orchestrator.Controller(config, Agents.state)                              # controller (includes planners and mixers)
    Controller.learning_agents(config.strategy, Learners)                                   # load learning agents
    Trajectory.load_planners(Controller.planners)                                           # link controller to trajectory 

    #%% initialize the data store
    # ---------------------------
    from data import data_manager
    Database = data_manager.History(Agents, Targets, Obstacles, Controller, Trajectory, 
                                    config.Ts, config.Tf, config.Ti, config.f)

    #%% Run Simulation
    # ----------------------
    t = config.Ti
    i = 1

    if config.verbose == 1:
        print('starting simulation with ',config.nAgents,' agents.')

    while round(t,3) < config.Tf:
        
        # initialize keyword arguments
        # ----------------------------
        kwargs = {}
        
        # Evolve the target
        # -----------------    
        Targets.evolve(t)
        
        # Update the obstacles (if required)
        # ----------------------------------
        Obstacles.evolve(Targets.targets, Agents.state, config.nAgents)

        # Evolve the states
        # -----------------
        Agents.evolve(Controller.cmd, Controller.pin_matrix, t, config.Ts)
        
        # Store results 
        # -------------
        Database.update(Agents, Targets, Obstacles, Controller, Trajectory, t, config.f, i)
        
        # Increment 
        # ---------
        t += config.Ts
        i += 1
        
        # print progress
        if config.verbose == 1 and (round(t,2)).is_integer():
            print(round(t,1),' of ',config.Tf,' sec completed.')
        
        # Update learning 
        # ---------------
        kwargs = learner.conductor.update_args(Agents, Controller, config.strategy, kwargs)

        # Compute Trajectory
        # --------------------

        #kwargs = planner.trajectory.update_trajectory_args(Agents, Trajectory, Controller, config.strategy, kwargs)
        kwargs['sorted_neighs'] = Trajectory.sorted_neighs
        kwargs['i'] = i
        kwargs['t'] = t

        Trajectory.update(config.strategy, Agents.state, Targets.targets, **kwargs)
                            
        # Compute the commads (next step)
        # --------------------------------  
        if config.strategy == 'pinning_lattice' and config.dynamics == 'quadcopter':
            kwargs['quads_headings'] = Agents.quads_headings
                        
        Controller.commands(Agents.state, config.strategy, Agents.centroid, Targets.targets, Obstacles.obstacles_plus, Obstacles.walls, Trajectory.trajectory, config.dynamics, **kwargs) 

    return Database, Controller 

# entry point: simulator + analysis
# ----------------------------------
#def main(config_path=os.path.join('config', 'config.json')):
def main(profile='default'):

    import json
    from data import data_manager

    #config = cfg.Config(config_path)
    config = cfg.Config(data=cfg.load_profile(profile))

    # define data paths
    data_directory  = config.data_dir
    data_file       = config.data_file
    data_file_path  = os.path.join(data_directory, data_file)

    # run the simulator
    # -----------------
    Database, Controller = simulate(config)

    #%% Save data
    # -----------
    if config.verbose == 1:
        print('saving data.')

    # record the flight data 
    data_manager.save_data_HDF5(Database, data_file_path)
    # record the config 
    with open(os.path.join(data_directory, 'config.json'), 'w') as f:     
        json.dump(config._data, f, indent=4)
    
    if hasattr(Controller, 'Learners'):
        for learner in Controller.Learners:
            data_manager.save_data_HDF5(Controller.Learners[learner], os.path.join(data_directory, f"data_learner_{learner}.h5"))

    if config.verbose == 1:
        print('done.')
        
    #%% Produce plots
    # --------------
    if config.plot_results:
        import visualization.plot_sim as plot_sim

        if config.verbose == 1:
            print('building plots.')

        plot_sim.plotMe(data_file_path)

    #%% Produce animation of simulation
    # --------------------------------- 
    if config.animate_results:
        import visualization.animation_sim as animation_sim

        if config.verbose == 1:
            print('building animation.')
            
        ani = animation_sim.animateMe(data_file_path, config.Ts, config.dimens, config.strategy)

    #%% experimental save
    if config.experimental_save:
        from experiments.experiment_manager import save_experiment
        save_experiment()

#%% Entry point
# ------------
if __name__ == "__main__":

    import argparse
    parser = argparse.ArgumentParser(description="multi-agent swarm simulator")
    parser.add_argument('--profile', default='default',
                        help="profile in config/profiles/ (default: default)")
    args = parser.parse_args()

    main(args.profile)

