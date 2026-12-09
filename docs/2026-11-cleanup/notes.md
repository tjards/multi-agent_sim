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

### Fixed bug in quadcopter controller.
- note: bug found: Each quadcopter controller overwrites the shared att_P_gain array, so only agent 0 gets the intended yaw weight and the rest get 1.0. --> yaw_w per agent in one run: [0.1875, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0] 
- needed to copy per-controller P gains,. 

### physics checks 	
- Tolerant checks of whether results make sense (finite values, speed limits, no collisions, moves toward target), on the existing scenarios	
- behaviour tests asks if the results are logical
- differs from the regression test, which just ask if anything has changed 
- done and tested 261207_behaviour_tests




## To do

### profiles 
- Named config profiles (e.g. python main.py --profile pinning_quad) instead of hand-editing config.json; command-line arguments; validate a config when it loads (pulling in what allowable_configs checks) so a bad config fails early with a clear message	

### explicit RNG	
- Replace the shared global np.random/random with one rng object passed down explicitly. Changes to random draws then stop affecting unrelated code, and runs can be made independent	

### thoughts

- I think RL is a step too far for this repo, maybe move to a separate repo. For now, no change. 
- harness/_prepare_wdir needed only because the simulator uses hard-coded relative paths, go back and fix that in the simulator. Then this function can be removed.
- harness/_run_sim_process: replace with a direct in-process call once config is passed explicitly
- both above, config is read at import time, and modules are imported only once per process
- history is huge and cumberson, maybe slimd down
- history shoudl feed a modified webshepherd interface, faster and smoother 
- consider selective testing, which only runs scenarios that have been ediited since last baseline. 
