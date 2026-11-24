import mpmath as mp
mp.mp.dps=30
K=50304;n=32
H=mp.fsum(mp.mpf(1)/i for i in range(1,K+1))
pis=[mp.mpf(1)/(i*H) for i in range(1,K+1)]
inc=[1-(1-p)**n for p in pis]
c=2*mp.sqrt(2/mp.pi)
s_abs=mp.fsum(abs(p-mp.mpf(1)/K)*q for p,q in zip(pis,inc))
s_signed=mp.fsum((p-mp.mpf(1)/K)*q for p,q in zip(pis,inc))
s_pi=mp.fsum(p*q for p,q in zip(pis,inc))
ED=mp.fsum(inc)
print("2sqrt(2/pi)=",c)
print("E sum_C |pi-1/K| =",s_abs," x c =",s_abs*c)
print("E sum_C (pi-1/K) x c =",s_signed*c, " E sum_C pi x c =",s_pi*c)
print("(8/pi) E D=",8/mp.pi*ED, " (8/pi)(ED+1)=",8/mp.pi*(ED+1))
print("classes with pi<1/K:", sum(1 for p in pis if p<mp.mpf(1)/K))
