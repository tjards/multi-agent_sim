# Spring cleaning 2026 

The repo has gotten a bit out of control. Time to cleanup.

## Done

### Clean up the working tree, set a nice baseline 
- git switched to 261203_tests
- fixed minor items noted in -m 
- baselined to (tag):baseline-2026-12

### Regression harness
- Goal: one function runs named scenarios in isolation and returns results. Compares to baseline later.
- working on 261203_tests 
- creating scenarios in test 
- commited

### run scenarios against baselines 
- make_baslines done, moving on to run scenarios
- test_regression works, asks does each scenrio produce same history as its basleine
- also moved allowable configs into into its own folder
- runs well with  python -m pytest tests -v 

### Getting rid of old learning code

- 261206_learner_cleanup
- created a tag: pre-learner-cleanup
- git rm learner/QL_learning_lattice.py learner/gradient_estimator.py
- regression passed. 

### Cleanup config imports
- agents, targets, and obsctales now draw configs from main, not themeselves
- quadcopter conditionalk important gone, now import always (cheap), but only objectify on condition


### Harness adjust for above configs 
- break apart physics and analysis 
- note: bug found: Each quadcopter controller overwrites the shared att_P_gain array, so only agent 0 gets the intended yaw weight and the rest get 1.0. --> yaw_w per agent in one run: [0.1875, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]





## To do

- I think RL is a step too far for this repo, maybe move to a separate repo. For now, no change. 
- harness/_prepare_wdir needed only because the simulator uses hard-coded relative paths, go back and fix that in the simulator. Then this function can be removed.
- harness/_run_sim_process: replace with a direct in-process call once config is passed explicitly
- both above, config is read at import time, and modules are imported only once per process
- history is huge and cumberson, maybe slimd down
- history shoudl feed a modified webshepherd interface, faster and smoother 
- consider selective testing, which only runs scenarios that have been ediited since last baseline. 
