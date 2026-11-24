from fractions import Fraction as F
from math import comb
import mpmath as mp
mp.mp.dps=50
K=50304; P=32
# Stirling numbers 2nd kind up to 32*? (need 32 for B=1)
def stirling(n):
    S=[[0]*(n+1) for _ in range(n+1)]; S[0][0]=1
    for i in range(1,n+1):
        for k in range(1,i+1): S[i][k]=k*S[i-1][k]+S[i-1][k-1]
    return S
S=stirling(P)
def ff(x,k):
    r=1
    for i in range(k): r*=x-i
    return r
den=K**P
pd={d:F(S[P][d]*ff(K,d),den) for d in range(1,P+1)}
# P(held d2 distinct, all outside step set of size d1)
Pj={}; Pjc={}
for d1 in range(1,P+1):
    for d2 in range(1,P+1):
        j=64-d1-d2
        p_dis=pd[d1]*F(S[P][d2]*ff(K-d1,d2),den)
        Pjc[j]=Pjc.get(j,0)-p_dis
# total P(j): 64 draws distinct count
S64=stirling(64)
for j in range(0,6):
    d=64-j
    Pj[j]=F(S64[64][d]*ff(K,d),K**64)
    Pjc[j]=Pj[j]+Pjc.get(j,0)
Pc=1-sum(pd[d]*F(K-d,K)**P for d in pd)
print("P_c",float(Pc), "check sum strata", float(sum(Pjc[j] for j in range(6))))
tail=Pc
for j in range(6):
    tail-=Pjc[j]
    print(j,"P(j)=%.7e"%float(Pj[j]),"P(j&c)=%.7e"%float(Pjc[j]),"share=%.7e"%float(Pjc[j]/Pc),"tail beyond=%.4e"%float(tail/Pc))
# clean single coincidence: all 64 ids have exactly 63 distinct, the repeated pair is (step p, held q)
p1=F(ff(K,63),K**64)
print("clean single prob each %.7e  x1024=%.7e"%(float(p1),float(1024*p1)))
print("j=1 stratum P(j=1&c) / p1 =", float(Pjc[1]/p1))
# B table
for B in (1,2,4,16,256):
    n=32*B
    Ed=K*(1-mp.mpf(1-mp.mpf(1)/K)**n)
    # P_c(B)=1-E[(1-d/K)^n]: use P(no held id in step set)= sum over held distinct? symmetric: = E over step distinct d
    # compute via exact formula: P(disjoint)=sum_{d1,d2} S(n,d1)S(n,d2)(K)_{d1+d2}/K^{2n}; use mp approx via inclusion
    # alternative: P(disjoint)=E[(1-d/K)^n]; distribution of d via recursion (Markov chain) in mp
    dist=[mp.mpf(0)]*(n+1); dist[0]=mp.mpf(1)
    for t in range(n):
        new=[mp.mpf(0)]*(n+1)
        for d in range(t+1):
            if dist[d]==0: continue
            new[d]+=dist[d]*mp.mpf(d)/K
            new[d+1]+=dist[d]*mp.mpf(K-d)/K
        dist=new
    pc=1-mp.fsum(dist[d]*(mp.mpf(K-d)/K)**n for d in range(n+1))
    print("B",B,"E pairs %.4g"%(n*n/K),"P_c %.6g"%float(pc),"firstorder %.4g"%float(1-mp.e**(-1024*B*B/mp.mpf(K))),"P(held in step) %.4g"%float(Ed/K))
