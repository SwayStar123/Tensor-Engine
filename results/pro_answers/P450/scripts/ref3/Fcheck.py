import numpy as np
from numpy.polynomial.hermite_e import hermegauss
x,w = hermegauss(200); w=w/w.sum()
U=x[:,None]; V=x[None,:]; W=w[:,None]*w[None,:]
c=[0.464402902448,-0.240159645734,0.319726749256,-0.652472034984,1.78147013608]
for a in [0.05,0.1,0.2]:
    F=(W*V*np.tanh(U+a*V/np.cosh(U)**2)).sum()
    ps=[sum(c[j]*a**(2*j+1) for j in range(J)) for J in (1,2,3,4,5)]
    print(a, F, ['%.3e'%(F-p) for p in ps])
