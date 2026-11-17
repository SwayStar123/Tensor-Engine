from ada_common import *
import time
rng = np.random.default_rng(11)
def mc(m, n, K, N):
    S=[];Gg=[];Ss=[];Gs=[]
    for _ in range(N):
        U = rng.standard_normal((m, K)); V = rng.standard_normal((n, K)); G = U@V.T
        Fs = ns_matrix(np.sign(G)); S.append((Fs**2).sum()); Gg.append((G*Fs).sum())
        W = (ALPHA*G/np.sqrt(K)+BETA*rng.standard_normal((m, n)))/np.sqrt(n)
        Fw = ns_matrix(W); Ss.append((Fw**2).sum()); Gs.append((G*Fw).sum())
    f = lambda v: (np.mean(v), np.std(v)/np.sqrt(len(v)))
    return f(S), f(Gg), f(Ss), f(Gs)
shapes = [(16,16,4,400),(16,16,16,400),(32,64,8,300),(32,32,32,300),(64,64,16,200),(64,256,8,200),(256,64,64,100),(256,256,4,60),(256,256,16,60),(512,512,8,12),(1024,1024,32,4),(2048,2048,512,2),(256,1024,64,6),(1024,256,64,6)]
for (m,n,K,N) in shapes:
    t0=time.time(); r = mc(m,n,K,N); tm=time.time()-t0
    t0=time.time(); f = free(m,n,K) if min(m,n) >= 256 else free_real(m,n,K,Nu=10000); tf=time.time()-t0
    rels = [f["S"]/r[0][0]-1, f["G"]/r[1][0]-1, f["S"]/r[2][0]-1, f["G"]/r[3][0]-1]
    se = [r[0][1]/r[0][0], r[1][1]/r[1][0], r[2][1]/r[2][0], r[3][1]/r[3][0]]
    ok = all(abs(x) < 0.03+3*s for x, s in zip(rels, se))
    check("m=%d n=%d K=%d" % (m,n,K), ok, "free S=%.5g G=%.5g | rel vs real: S %+.4f G %+.4f | vs surrogate: S %+.4f G %+.4f | MC rel.se %.4f %.4f | MC %.0fs free%s %.1fs" % (f["S"], f["G"], rels[0], rels[1], rels[2], rels[3], se[0], se[1], tm, '' if min(m,n)>=256 else '(real-axis)', tf))
for (m,n,K) in [(4096,4096,1024),(4096,1024,4096),(16,4096,16),(32,32,32),(64,64,16)]:
    t0=time.time(); f = free(m,n,K) if min(m,n) >= 256 else free_real(m,n,K,Nu=10000); print("timing free() m=%d n=%d K=%d: %.2fs  S=%.5g G=%.5g mass=%.6f mean=%.6f" % (m,n,K,time.time()-t0,f["S"],f["G"],f.get("mass", f.get("mass_cont")),f["mean"]))
finish()
