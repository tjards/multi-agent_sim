# Spring cleaning 2026 

The repo has gotten a bit out of control. Time to cleanup.

## Clean up the working tree, set a nice baseline 

progress:
- git switched to 261203_tests
- fixed minor items noted in -m 
- baselined to (tag):baseline-2026-12

## Regression harness

progress:
- Goal: one function runs named scenarios in isolation and returns results. Compares to baseline later.
- working on 261203_tests 
- creating scenarios in test 

todo:
- harness/_prepare_wdir needed only because the simulator uses hard-coded relative paths, go back and fix that in the simulator. Then this function can be removed.
- harness/_run_sim_process: replace with a direct in-process call once config is passed explicitly
- both above, config is read at import time, and modules are imported only once per process


