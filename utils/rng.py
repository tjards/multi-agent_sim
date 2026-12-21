# centralized randomness for reproduceability 
# note: using both np and random for now, consolidate later and rebaseline

# imports (standard)
import numpy as np
import random

# create once from seed, pass around as needed
class RNG:
    def __init__(self, seed):
        self.np = np.random.RandomState(seed)
        self.py = random.Random(seed)