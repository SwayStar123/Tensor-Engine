import sympy as sp
x=sp.symbols('x')  # x = a/V, a=(p+1)/m
F=lambda t: 1/(1-t)       # F at width V: n/(n-p-1) = 1/(1-a/V)
y0,y1,y2=F(2*x),F(x),F(x/2)   # V/2, V, 2V
d0,d1=y0-y1,y1-y2
est=d1-(d0-2*d1)/3
true=y2-1
err=sp.series(true-est,x,0,7).removeO()
print(sp.expand(err))
print(sp.series((true-est)/(x**3),x,0,4))
# remainder bound used by engine |d0-2d1|/6
import math
def num(a,V):
    t=a/V
    Y0,Y1,Y2=1/(1-2*t),1/(1-t),1/(1-t/2)
    D0,D1=Y0-Y1,Y1-Y2
    return (Y2-1)-(D1-(D0-2*D1)/3), abs(D0-2*D1)/6, Y2
for p,m in ((64,4),(32,4),(192,4),(64,2)):
    a=(p+1)/m
    for V in (16,32,48,64,68,92,128):
        if 2*a/V<1:
            e,b,Y2=num(a,V)
            print(p,m,V,'rule err',e,'rel',e/Y2,'budget(c2 term)',b)
