import numpy as np
from onset import onset
A=[[0,3],[1,0]]
for d in [(2,2),(1,2),(2,1)]:
    Ts=[onset([n**-d[0], n**-d[1]], A) for n in [1e2,1e3,1e4]]
    print(d, ['%.4g'%T for T in Ts], 'slopes', [round(np.log10(Ts[i+1]/Ts[i]),4) for i in range(2)])
