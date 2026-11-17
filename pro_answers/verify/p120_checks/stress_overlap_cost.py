import sys,time
sys.path.insert(0,'/home/user/pr295')
from tensor_engine import softmax_moments as sm
for n,s,r in [(8,3,0.5),(8,30,0.5),(8,30,-0.9),(10000,10,0.5),(10000,30,0.99),(1000000,10,0.5)]:
    t=time.time()
    try: c=sm.overlap(n,float(s),r); print("overlap",n,s,r,c.value,c.bound/c.value,round(time.time()-t,1),flush=True)
    except Exception as e: print("overlap",n,s,r,"ERR",e,round(time.time()-t,1),flush=True)
for n,s in [(10**6,30.0),(10**6,10.0)]:
    t=time.time(); r=sm.row_moments(n,1,s,4,None); print("rows",n,s,r[(4,),0].value, r[(),4].value, r[(),4].bound/r[(),4].value, round(time.time()-t,1),flush=True)
for s in [0.01,1e-4]:
    t=time.time(); r=sm.row_moments(100,1,s,4,None); print("rows small",s,r[(4,),0].value, r[(4,),0].bound/r[(4,),0].value, round(time.time()-t,1),flush=True)
