import time
from common import *
t=time.time()
cfg = cfg_for(256, -8, 1, 16, 256)
traced, derivation, rules = arms.engine(cfg)
print("engine", time.time()-t, flush=True)
