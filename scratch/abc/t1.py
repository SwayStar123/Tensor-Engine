from common import *
validate.first_step_rows=lambda step,positions,axis: positions.get(axis)==0
t=time.time()
r=validate.measure(ray,SGD,"t",(1,2),BASE,DEPTH,batch=8,seq=1,seeds=2,base_lr=0.03,derivation=deriv(),edit_rules=mk_edit("A"),step=(1,2,4))
print(time.time()-t)
for s in r:
    d=r[s][2][1]; print(s,[k for k in d if k[0] in("own","update")][:3], {k:np.mean(v) for k,v in d.items() if k[0]=="own"})
