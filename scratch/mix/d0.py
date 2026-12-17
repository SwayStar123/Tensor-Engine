import time, pickle, sys
from fractions import Fraction
from tensor_engine import SGD, derive_for
from tensor_engine.model_zoo.models import readout_into_stack
t0=time.time()
g = readout_into_stack()
d = derive_for(g, SGD)
print("two", time.time()-t0, flush=True)
print(type(d.certificates), len(d.certificates))
for c in d.certificates:
    print(type(c).__name__, c.label, len(c.rows), len(c.names), len(getattr(c,'steps',[])))
print(d.rule if hasattr(d,'rule') else None)
