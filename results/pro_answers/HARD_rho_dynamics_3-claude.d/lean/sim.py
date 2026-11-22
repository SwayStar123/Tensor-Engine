import numpy as np
rng = np.random.default_rng(0)
def norm(x): return x/np.sqrt(np.mean(x**2)+1)
for sign in (-1.0, +1.0):
    for L in (32, 64, 128, 256, 512):
        n=m=L; N=L-1; k=N**-0.5
        x0=np.ones(n); u0=norm(x0)
        s_model=np.zeros(n); x=x0.copy(); amps=[]
        for l in range(L):
            Wa=N**-0.5*rng.standard_normal((m,n))
            a=Wa@u0; tau=(a>0).astype(float)
            dW=sign*(1/m)*np.outer(np.ones(n),tau)   # W_b after one step (W0=0)
            s_model+=k*dW@np.maximum(a,0)            # model: shared channel at the base point
            x=x+k*dW@np.maximum(Wa@norm(x),0)        # executed trained network
            amps.append(np.maximum(a,0).mean())
        print(f"sign {sign:+.0f} L={L:4d} min amp {min(amps):.3f}  model ms(s_L)={np.mean(s_model**2):9.3f}  executed ms(x_L-x_0)={np.mean((x-x0)**2):9.3f}")
