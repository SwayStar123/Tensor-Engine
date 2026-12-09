import mpmath as mp
mp.mp.dps=30
t1=mp.mpf('-1.849404724596502748085988'); t2=mp.mpf('1.929012734475973211518769'); t3=mp.mpf(5)/2
def He(m,x): return mp.hermite(m, x/mp.sqrt(2))*mp.mpf(2)**(-mp.mpf(m)/2)  # probabilists
pdf=lambda x: mp.exp(-x*x/2)/mp.sqrt(2*mp.pi)
q=lambda x: mp.sign((x-t1)*(x-t2)*(x-t3))
for m in range(0,7):
    v=sum(s*mp.quad(lambda x: He(m,x)*pdf(x),[a,b]) for s,(a,b) in zip([-1,1,-1,1],[(-mp.inf,t1),(t1,t2),(t2,t3),(t3,mp.inf)]))
    print(m, mp.nstr(v,8))
# check He def
print(mp.nstr(He(4,mp.mpf(1.3)),10), 1.3**4-6*1.3**2+3)
