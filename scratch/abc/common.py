import sys, time, pickle; sys.path.insert(0,'/home/user/Tensor-Engine')
import torch; torch.set_num_threads(3)
from dataclasses import replace
from fractions import Fraction
import numpy as np
from tensor_engine import SGD, Mono, derive_for, parameterize, validate
from tensor_engine.model_zoo.models import readout_into_stack
RATES = {"depth": Fraction(1), "outer": Fraction(1)}
BASE = {"a": 32, "b": 32, "f": 32, "in": 32, "out": 32}; DEPTH = {"mid": 2}
graph = readout_into_stack()
ray = graph.along(RATES, axis="t")
own = derive_for(ray, SGD, init_independent_of=("depth",))
two = derive_for(graph, SGD)
two_rules = parameterize(two, SGD)
Bd = derive_for(graph, SGD, replace(two.assumptions, desiderata=("nondegenerate",)))
B_rules = parameterize(Bd, SGD)
F=Fraction
H=F(1,2)
# (init, lr) exponents of t
TABLE = {
 "A": {"W_in":(0,1),"W_a":(-H,0),"merge":(-1,-1),"mid.up":(0,F(3,2)),"mid.down":(None,H),"split":(0,1),"W_out":(-1,-1)},
 "B": {"W_in":(0,0),"W_a":(-H,-1),"merge":(-H,-1),"mid.up":(0,1),"mid.down":(None,1),"split":(0,1),"W_out":(-1,-1)},
 "C": {"W_in":(0,1),"W_a":(-H,0),"merge":(-1,-1),"mid.up":(0,1),"mid.down":(None,1),"split":(0,1),"W_out":(-1,-1)},
}
FACTORS={"mid.res": Mono.of(t=-1)}
def mk_edit(arm):
    tab=TABLE[arm]
    def edit(rules):
        for key in rules:
            n=str(key).split("__")[0]
            if n not in tab: raise KeyError(str(key))
            i,l=tab[n]
            kw=dict(multiplier=Mono.of(t=0), lr=Mono.of(t=l))
            if i is not None: kw["init_std"]=Mono.of(t=i)
            rules[key]=replace(rules[key], **kw)
        return rules
    return edit
def deriv(): return replace(own, factors=FACTORS)
