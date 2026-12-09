import numpy as np
from math import erf, sqrt, pi
x = np.linspace(-6, 6, 2401); dx = x[1]-x[0]
phi = np.exp(-x**2/2)/np.sqrt(2*np.pi)
Phi = 0.5*(1+np.vectorize(erf)(x/np.sqrt(2)))
rho = 1 - 2*np.abs(Phi[:,None]-Phi[None,:])
K = (2/np.pi)*np.arcsin(np.clip(rho,-1,1))
w = x*phi*dx
v4 = w @ K @ w
m = (np.abs(x) <= 1)
w5 = np.cos(x)*phi*dx*m
v5 = w5 @ K @ w5
print('Ex6.4 limit sd', np.sqrt(v4), ' Ex6.5 limit sd', np.sqrt(v5))
