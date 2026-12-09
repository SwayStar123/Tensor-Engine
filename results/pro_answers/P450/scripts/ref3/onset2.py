import numpy as np, mpmath as mp
from scipy.integrate import solve_ivp
print('(1/3)B(1/3,1/3) =', mp.beta(mp.mpf(1)/3, mp.mpf(1)/3)/3)
def onset(x0, A, lvl=0.5):
    A=np.array(A,float)
    # log variables for robustness: y=log x, ydot = prod x^A / x
    f=lambda t,y: np.exp(A@y - y)
    ev=lambda t,y: np.max(y)-np.log(lvl); ev.terminal=True
    s=solve_ivp(f,[0,1e14],np.log(x0),events=ev,rtol=1e-10,atol=1e-12,method='LSODA')
    return s.t_events[0][0]
A=[[0,2],[2,0]]
for n in [1e2,1e3,1e4]: print('Ex5.3 n=%g T/n=%.4f'%(n, onset([1/n,1/n**2],A)/n))
A=[[0,3],[1,0]]; al=np.linalg.solve(np.array(A)-np.eye(2),np.ones(2)); print('alpha=(A-I)^-1 1 =',al, 'Perron', np.sqrt(3))
d=2; Ts=[]
for n in [1e2,1e3,1e4,1e5]:
    T=onset([n**-d,n**-d],A); Ts.append(T); print('uniform d=2 n=%g T=%.4e T/n^(d/alpha_max)=%.4f T/n^(d(theta-1))=%.4f'%(n,T,T/n**(d/al.max()),T/n**(d*(np.sqrt(3)-1))))
print('loglog slopes', np.diff(np.log(Ts))/np.log(10))
for dd in [(1,2),(2,1),(1,3)]:
    Ts=[onset([n**-dd[0],n**-dd[1]],A) for n in [1e3,1e4,1e5]]
    print('A=[[0,3],[1,0]] d=',dd,'slopes',np.round(np.diff(np.log(Ts))/np.log(10),4),'pred min d_i/alpha_i =',min(dd[0]/2,dd[1]/1))
