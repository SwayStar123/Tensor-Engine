import numpy as np, torch
D="/home/user/wt-strata/results/pro_answers/kappa_trained_batch.d/"
c=np.load(D+"data/counts.npy").astype(np.float64); law=torch.tensor(c/c.sum())
p=law.numpy(); top=np.argsort(p)[::-1][:20]
# replicate the seeds' draws
for s in range(200,207):
    g=torch.Generator().manual_seed(s)
    dr=lambda r: torch.multinomial(law, r*32, True, generator=g)
    st,ys,h=dr(256),dr(256),dr(256)
    z=np.load(D+f"runs/h256/batch_{s}.npz")
    cnt=torch.bincount(st,minlength=50304)[h].numpy()
    print(s,"count match",np.array_equal(cnt,z["count"]), "held top20 frac",round(float(np.isin(h.numpy(),top).mean()),4))
print("p top20 mass",p[top].sum())
g=torch.Generator().manual_seed(0)
big=torch.multinomial(law, 2_000_000, True, generator=g).numpy()
f=np.bincount(big,minlength=50304)/len(big)
print("large-sample top20 frac",np.isin(big,top).mean(), "max z over top20", np.max(np.abs(f[top]-p[top])/np.sqrt(p[top]/len(big))))
