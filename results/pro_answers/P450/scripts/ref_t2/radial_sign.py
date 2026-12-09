import numpy as np
t1,t2,t3=-1.849404724596502748085988,1.929012734475973211518769,2.5
q=lambda x: np.sign((x-t1)*(x-t2)*(x-t3)); g=lambda y:(y**4-6*y**2+3)+(y**5-10*y**3+15*y)
r=np.random.default_rng(0); c=0.5
for rep in range(2):
    z1=r.normal(size=8_000_000); z2=r.normal(size=8_000_000)
    X=z1; Y=c*z1+np.sqrt(1-c*c)*z2; R2=z1**2+z2**2
    F=q(X)*g(Y)
    print("E[F]=%.3f±%.3f  E[F*(R2-2)]=%.3f±%.3f"%(F.mean(),F.std()/np.sqrt(F.size),(F*(R2-2)).mean(),(F*(R2-2)).std()/np.sqrt(F.size)))
