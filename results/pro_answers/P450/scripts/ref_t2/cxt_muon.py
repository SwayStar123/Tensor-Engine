import numpy as np
exec(open('cxt.py').read().split("for opt in")[0])
for n in [200,800]:
    R=np.array([run(n,'muon',s) for s in range(4)])
    print('muon',n,"rho %.4f sqrt(n)rho %.3f control %.3f sv2/sv1 %.1e"%(R[:,0].mean(),np.sqrt(n)*R[:,0].mean(),R[:,1].mean(),R[:,2].max()))
# sign descent even k: dead factor check
r=np.random.default_rng(0)
for k in (2,3):
    print('sign k=',k, run(500,'sign',1,k=k,eta=3.0,y=1.0))
