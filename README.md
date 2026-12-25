<p align="center">
  <img src="./visualization/public/m-a_s.png" width="30%"/>
</p>

# Multi-agent Swarming Simulator

An open architecture multi-agent simulator for use by academic researchers. Implemented techniques include:

- Flocking (reynolds, starling, and olfati-saber)
- Structured swarming (lemniscates, encirclement)
- Shepherding
- Various lattice assembly techniques using pinning control

Agents make decentralized decisions asynchronously based on local information only. There is no global plan. Detailed project documentation is generated automatically by an LLM agent after significant updates and pushed [here](./docs/documentation.md). 



# Project Structure


```
├── requirements.txt         # python package dependencies
├── agents/                  # agent definitions
├── config/                  # configuration
│   ├── config.py            # assembles and validates configs 
│   ├── schema.json          # enforces structures and types
│   ├── profiles/            # select profile here
│   └── configs/             # detailed configs 
├── data/                    # data storage
├── experiments/             # consolidated data, configs, plots (when flagged)
├── learner/                 # learning-related modules
├── obstacles/               # obstacle definitions 
├── planner/                 # swarming techniques stored as "planners"
│   ├── trajectory.py        # placeholder for trajectory definitions
│   └── techniques/          # technique definitions
├── targets/                 # target definitions
├── tests/                   # test suite 
│   ├── configs/             # validate configs 
│   └── regression/          # compares against baselines
├── utils/                   # utility scripts 
├── venv/                    # python virtual environment
├── visualization/           # animations and plots
├── orchestrator.py          # master controller (integrates all other components)
├── main.py                  # main script
```

# Methodology

- The swarming techniques above are all implemented as high-level trajectory planners, assuming underlying double integrator dynamics. 
- When quadcopter dynamics are applicable, these command signals - which take the form of accelerations in Cartesian space - are then converted into velocity setpoints.
- The quadcopters make use of 3 nested control loops (translational velocity, angular position, and angular velocity) to track the desired trajectory.
- Here's how the systems architecture works:

```mermaid
%%{init: {'themeVariables': {'fontSize': '11px'}, 'flowchart': {'nodeSpacing': 20, 'rankSpacing': 30}}}%%
flowchart TD
    A["Entry \nmain.py --profile [selected]"] --> C["Assemble profile configs\nconfig/config.py"]
    C --> B["Build system\norchestrator.py"]
    B --> D["Simulation loop"]
    D --> E["Evolve dynamics\nagents.py"]
    E --> F["Plan trajectory\nplanner/techniques/[selected].py"]
    F --> G["Compute control\norchestrator.py"]
    G --> H["Store data\ndata_manager.py"]
    H --> D
    H --> R["Save results\ndata/data/data.h5"]
    R --> I["Visualize\nanimation_sim.py\nplot_sim.py"]
```

# Examples

Below are some thematic examples, including visualizations.

- [Basic Interactions](./docs/readme_subpages/interactions.md) 
- [Dynamic Structures with Reinforcement Learning](./docs/readme_subpages/dynamic_structures.md) 
- [Malicious Agents](./docs/readme_subpages/malicious_agents.md) 

# Setup

Create and activate the virtual environment:

```bash
source venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

# Operation

A fairly comprehensive test suite is provided and can be run as follows:

```bash
python -m pytest tests -v 
```

To run a simulation, select the desired profile and run as follows from the root folder:

```bash
python main.py --profile pinning_quad_3d 
```
You may also specify custom profiles. For more information on custom profiles, see [docs](./docs/documentation.md#configuration-system). 

# Adding your own strategy

Each swarming strategy is self-contained in `planner/techniques/<name>.py`. The rest of the sim is agnostic to the selected planner and engages with it polymorphically, so long as it follows the steps below. 

### 1. Write the planner logic

The file name is the planner name. The class must be called `Planner` and inherit from `BasePlanner` at `planner/base.py` (well-commented, should be self-explanatory). Note: use `self.rng` for anything random for clean reproducibility. 

### 2. Define the parameters 

Add a config file that defines your parameters at `config/configs/techniques/<name>.json`. Name has to match the planner. 

### 3. Allow your planner 

Add your planner name to the list of allowed strategies under `config/schema.json`. 

### 4. Add your planner to a profile

Create a custom profile `config/profiles/<name>.json`. I recommend just using `config/profiles/default.json` as a template and set your `"strategy": "<name>"`.   

### 5. Run

```bash
python -m pytest tests -v 
python main.py --profile <name>
```

# References 

1. Craig Reynolds, ["Flocks, Herds, and Schools:A Distributed Behavioral Model"](https://www.red3d.com/cwr/papers/1987/boids.html), *Computer Graphics, 21(4) (SIGGRAPH '87 Conference Proceedings)*, pages 25-34, 1987.
2. Reza Olfati-Saber, ["Flocking for Multi-Agent Dynamic Systems: Algorithms and Theory"](https://ieeexplore.ieee.org/document/1605401), *IEEE Transactions on Automatic Control*, 
Vol. 51 (3), 2006.
3. H. Hildenbrandt, C. Carere, and C.K. Hemelrijk,["Self-organized aerial displays of thousands of starlings: a model"](https://academic.oup.com/beheco/article/21/6/1349/333856?login=false), *Behavioral Ecology*, Volume 21, Issue 6, pages 1349–1359, 2010.
4. P. T. Jardine and S. N. Givigi, ["Flocks, Mobs, and Figure Eights: Swarming as a Lemniscatic Arch"](https://ieeexplore.ieee.org/document/9931405), *IEEE Transactions on Network Science and Engineering*, 2022.
5. Kléber M. Cabral, Sidney N. Givigi, and Peter T. Jardine, [Autonomous assembly of structures using pinning control and formation algorithms](https://ieeexplore-ieee-org.proxy.queensu.ca/document/9275901) in 2020 IEEE International Systems Conference (SysCon), 07 Dec 2020
6. S. Van Havermaet et al. ["Steering herds away from dangers in dynamic environments"](https://royalsocietypublishing.org/doi/10.1098/rsos.230015) in *Royal Society Open Science*, 2023
7. C. Zhang, H. Yang, B. Jiang and M. Cao, ["Flocking Control Against Malicious Agent"](https://ieeexplore.ieee.org/document/10264142) in *IEEE Transactions on Automatic Control*, vol. 69, no. 5, pp. 3278-3285, May 2024
8. P. T. Jardine and S. Givigi, ["Emergent homeomorphic curves in swarms"](https://doi.org/10.1016/j.automatica.2025.112221) in *Automatica*, vol. 176, 2025
9. P. T. Jardine and S. Givigi, ["Agree to Disagree: Consensus-free Flocking under Constraints"](https://arxiv.org/abs/2601.19119) in *arXiv*
10. Credit goes to [bobzwik](https://github.com/bobzwik) for providing the majority of the [Quadcopter dynamics module](https://github.com/tjards/multi-agent_sim/tree/master/agents/quadcopter_module) code under MIT licence, which I modified to suit this application (portions of the code are annotated appropriately)
11. Credit goes to [ericjhkim](https://github.com/ericjhkim) for providing code for prism agent shape

# Citing

If you'd like to cite this work, here's a bibtex example:

`@techreport{Jardine-2026,
  title={m-a_s: Multi-agent Swarming Simulator},
  author={Jardine, P.T.},
  year={2026},
  institution={Queen's University, Kingston, Ontario},
  type={GitHub Repository},
}`

Alternatively, you can cite any of my related papers, which are listed in [Google Scholar](https://scholar.google.com/citations?hl=en&user=RGlv4ZUAAAAJ&view_op=list_works&sortby=pubdate).

# Disclosure of AI-assisted development

Generative artificial intelligence (AI) tools, including Anthropic's Claude Code, were used to assist in the development of this software, primarily for documentation, visualization, and code testing. 













 

