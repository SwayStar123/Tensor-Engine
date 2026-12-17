import pickle,numpy as np,sys
for regime in ("fresh","fixed"):
  for lr in sys.argv[1:]:
    for arm in "ABC":
        try: D=pickle.load(open(f"{regime}_{arm}_{lr}.pkl","rb"))
        except FileNotFoundError: continue
        L=D["loss"]
        print(regime,lr,arm,"CE loss mean over seeds at steps 1,16,128,512 | frac seeds with loss>ln(classes)+... (max seed) ")
        for r in (1,32):
            m=L[r][:,:,0]; print(f"   ratio {r}: "+" ".join(f"{s}:{m[:,s-1].mean():.3g}(max {m[:,s-1].max():.3g})" for s in (1,16,128,512)), "| mean of steps 1-512 per-step loss", round(float(m.mean()),3))
