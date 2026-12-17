from fractions import Fraction
from tensor_engine import SGD, derive_for, parameterize
from tensor_engine.model_zoo.models import readout_into_stack
g = readout_into_stack()
d = derive_for(g.along({"depth": Fraction(1), "outer": Fraction(1)}, axis="t"), SGD, init_independent_of=("depth",))
r = parameterize(d, SGD)
print(type(r))
for name in dir(r):
    if not name.startswith("_"): print(name)
for k, v in r.items():
    a = getattr(v, "assumes", None)
    print(k, type(v).__name__, "lr", getattr(v, "lr", None), "| assumes has start-premise:", None if a is None else [x for x in a if "start" in str(x)][:2], "| n assumes", None if a is None else len(a))
