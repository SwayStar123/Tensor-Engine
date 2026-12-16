import sys; sys.path.insert(0,'/home/user/Tensor-Engine')
from dataclasses import replace
from fractions import Fraction
from tensor_engine import SGD, derive_for, parameterize, validate
from tensor_engine.model_zoo.models import readout_into_stack
RATES = {"depth": Fraction(1), "outer": Fraction(1)}
ray = readout_into_stack().along(RATES, axis="t")
A = derive_for(ray, SGD, init_independent_of=("depth",))
B = derive_for(ray, SGD, replace(A.assumptions, desiderata=("nondegenerate",)))
for n,d in (("A",A),("B",B)):
    print(n, d.factors)
    for k,r in parameterize(d,SGD).items(): print(" ",k,"init",r.init_std,"lr",r.lr,"mult",r.multiplier)
