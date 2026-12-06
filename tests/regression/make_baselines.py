'''

Generates baselines against which the tested code will be compared.
These are the known goods. 

To use (from the repo root):
venv/bin/python tests/regression/make_baselines.py                 # all missing baselines
venv/bin/python tests/regression/make_baselines.py pinning_3d      # just one (example)
venv/bin/python tests/regression/make_baselines.py --force         # overwrite baselines (force makes it deliberate)

'''

# imports (standard)
import subprocess
import os
import argparse
import sys 
import json 
import numpy as np
import datetime 
import platform 

# import (custom)
from harness import build_config, load_scenarios, run_scenario
from harness import BASELINE_DIR, REPO_ROOT

# -------------------
# PATHS
# -------------------

# note: CHANGE THIS if we want a different baseline
BASELINE_TAG    = "baseline-2026-12"
MANIFEST_PATH   = os.path.join(BASELINE_DIR, "manifest.json")

# ---------------
# HELPERS
# ---------------

# lets you run git commands from script 
def git(*args, check = True, text_only = False):
    result = subprocess.run(["git", *args], 
        cwd             =   REPO_ROOT, 
        capture_output  =   True, 
        text            =   True, 
        check           =   check)

    if text_only:
        return result.stdout.strip()
    else:
        return result  

# return True if differs from tag
def sim_code_changed(tag):
    result = git("diff", "--quiet", tag, "--", "*.py", ":!tests", 
                 check      =   False,
                 text_only  =   False)
    if result.returncode == 0:
        return False
    if result.returncode == 1:
        return True
    else:
        raise RuntimeError(f"git diff failed (exit {result.returncode}): {result.stderr.strip()}")

# record metadata 
def record_metadata():

    # get path 
    baselines_rel = os.path.relpath(BASELINE_DIR, REPO_ROOT) 

    # log what produced this file

    result = {
        "created":    datetime.datetime.now().isoformat(timespec="seconds"),
        "git_commit": git("rev-parse", "--short", "HEAD", text_only=True),
        "git_dirty":  bool(git("status", "--porcelain", "--", ".", f":!{baselines_rel}", text_only=True)),
        "python":     platform.python_version(),
        "numpy":      np.__version__,
        "platform":   platform.platform(),
    }

    return result 


# --------------
# MAIN     
# ---------------

def main():

    # define the terminal commands my script accepts (handling scenario names, force, changed code)
    parser = argparse.ArgumentParser(description = __doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("names", nargs="*", help="scenario names (default: all)")
    parser.add_argument("--force", action="store_true", help="overwrite existing baselines")
    parser.add_argument("--allow-changed-code", action="store_true",
                        help=f"allow simulator code that differs from {BASELINE_TAG}")
    args = parser.parse_args()    

    # safety check: note, argparse converts hyp-hens into under_scores, hence attribute name mismatch. 
    if sim_code_changed(BASELINE_TAG) and not args.allow_changed_code:
        sys.exit(f"sim code differs from {BASELINE_TAG}. See git diff {BASELINE_TAG} -- '*.py' ':!tests'\n"
                 f"if this change was intentional, (with caution) rerun with --allow-changed-code.") 

    # load the scenarios and make sure we know them
    common, scenarios   = load_scenarios()
    names               = args.names or list(scenarios) # leverage falsyness, if no name provided
    unknown             = [n for n in names if n not in scenarios] 
    if unknown:
        sys.exit(f"unknown scenario(s): , {unknown} \n" 
                 f"knowns: {list(scenarios)}")

    os.makedirs(BASELINE_DIR, exist_ok=True)

    # keep a running manifest 
    manifest = {}
    if os.path.exists(MANIFEST_PATH):
        with open(MANIFEST_PATH) as f:
            manifest = json.load(f)

    metadata = record_metadata()

    # run through each scenario
    for name in names:

        # make baseline file for this scenario (overwrite if --forced)
        path = os.path.join(BASELINE_DIR, f"{name}.npz")
        if os.path.exists(path) and not args.force:
            print(f"skip   {name:24s} (already exists, use --force to overwrite)")
            continue

        # run the scenario and save history
        history = run_scenario(build_config(scenarios[name], common))
        np.savez_compressed(path, **history)

        # log what produced this file
        manifest[name] = dict(metadata)


        print(f"wrote  {name:24s} ({os.path.getsize(path) / 1024:.0f} KB)")

    with open(MANIFEST_PATH, "w") as f:
        json.dump(manifest, f, indent=2, sort_keys=True)


if __name__ == "__main__":
    main()








