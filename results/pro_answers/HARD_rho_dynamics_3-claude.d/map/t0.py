import time, sys, torch, sim
n=int(sys.argv[1]); L=int(sys.argv[2]); T=int(sys.argv[3]); G=int(sys.argv[4])
p64 = torch.randn(64, 32, generator=torch.Generator().manual_seed(77_000 + 2), dtype=sim.DT)
t=time.time()
rh=[0.0411,0.0688,0.0530,0.0][:G]
o=sim.run(n,L,0.3,T,2,rh,probes={"p64":p64})
print(time.time()-t, [ (j-1)/(L-1) for j in o["J_p64"]], o["loss"][-1], o.get("flipfrac"))
