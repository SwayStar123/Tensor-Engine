import time, numpy as np
from toys import LinToy, MlpToy, run
for toy in (LinToy(), MlpToy()):
    t=time.time(); s=np.arange(-12,2,1.0)
    L=run(toy, np.repeat(s[:,None],toy.G,1), 0); print(type(toy).__name__, time.time()-t); print(np.round(L,4))
