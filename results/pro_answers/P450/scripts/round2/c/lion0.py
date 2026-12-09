# Lion, relu, frozen readout (b = 0): m_k -> 0 for every k at small t (Prop M2(c)); sign descent shown for contrast.
import numpy as np
from math import sqrt
from rowsim import run
for kind in ("lion", "sign"):
    for k in (2, 3, 4, 6):
        vals = [run(4000000, "relu", kind, 0.1, s, beta=(0.9, 0.99), steps=k, b=0.0) for s in range(8)]
        print(f"{kind} b=0 t=0.1 m_{k} = {np.mean(vals):.6f} +- {np.std(vals)/sqrt(8):.6f}", flush=True)
