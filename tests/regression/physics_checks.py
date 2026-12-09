'''
Sanity check on the physics 
- complements the broader regression tests
- note, physics failures could be due to tuning, ... etc


'''

# imports (standard)
import os
import json
import numpy as np

# --------------
# known issues (optional)
# --------------
KNOWN_ISSUES_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "known_issues.json")
with open(KNOWN_ISSUES_PATH) as f:
    KNOWN_ISSUES = json.load(f)
# reasons to skip a known issue (if listed in "skip:")
KNOWN_SKIPS = ["finite", "velocity", "separation"]

# --------------
# NaNs and infs
# --------------
def check_finite(hist):
    bad = []
    for key, value in hist.items():
        if np.issubdtype(value.dtype, np.number) and not np.isfinite(value).all():
            bad.append(key)
    if bad:
        return [f"finite check failed: {bad}"]
    return []

# ------------
# velocities
# ------------
v_tol = 1e-6
def check_velocity(hist, vmax):
    biggest = np.abs(hist['states_all'][:, 3:6, :]).max()  
    if biggest > vmax + v_tol:
        return [f"velocity check failed: {biggest:.3f} exceeds +/-{vmax}"]
    return []

# ------------------------
# collisions (separation)
# ------------------------
def check_separation(hist, rAgents):
    pos = hist['states_all'][:, 0:3, :]
    # use broadcasting to find differences
    diff = pos[:, :, :, None] - pos[:, :, None, :]
    dist = np.linalg.norm(diff, axis=1) 
    n = dist.shape[1]
    dist[:, range(n), range(n)] = np.inf # (ignore self distance)

    step, i, j = np.unravel_index(np.argmin(dist), dist.shape)

    # recall, rAgents is the physical size of the agent, not it's desired radius (that would be a diff fail)
    if dist[step, i, j] <= 2 * rAgents:
        return [f"collision check failed: agents {i} and {j} are {dist[step, i, j]:.3f} (< {2*rAgents}) apart, at step: {step}"]

    return []

# ------------------
# check the physics 
# ------------------
def check_physics(name, config, hist):
    skips = KNOWN_ISSUES.get(name, {}).get("skip", [])
    agents = config['agents']
    
    problems = []

    for skip in skips:
        if skip not in KNOWN_SKIPS:
            problems.append(f"known_issues.json: unknown skip '{skip}' for {name} (allowed: {KNOWN_SKIPS})")

    if "finite" not in skips:
        problems += check_finite(hist)
    if "velocity" not in skips:
        if agents['dynamics'] == 'double_integrator': # only valid for double_integrator
            problems += check_velocity(hist, agents['vmax'])
    if "separation" not in skips:
        problems += check_separation(hist, agents['rAgents'])
    return problems

