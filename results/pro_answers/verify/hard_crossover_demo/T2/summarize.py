import numpy as np, glob
W=[64,128,256,512,1024,2048]; TS=[1,5,20,100,500]
names=["step in-batch","step fresh","accum in-batch","accum fresh"]
for f in sorted(glob.glob("mc_*.npy")):
    mean,se,form=np.load(f)
    print("\n##",f[3:-4],"  ratio MC/formula (se), then [coherent share of formula at that n]")
    for j,nm in enumerate(names):
        print(" ",nm)
        for it,T in enumerate(TS):
            cells=[]
            for iw in (0,2,3,5):
                n=W[iw]
                # coherent share: 1 - nD/A2 using two widths to back out D: A2/n = D + (n-1+e)C
                cells.append(f"n={n}: {mean[it,iw,j]/form[it,iw,j]:.3f}({se[it,iw,j]/form[it,iw,j]:.3f})")
            # empirical crossover fan from MC: A2/n = D + n C fit through n=64 and n=2048
            a=mean[it,:,j]/np.array(W)
            C=(a[5]-a[0])/(W[5]-W[0]); D=a[0]-W[0]*C
            af=form[it,:,j]/np.array(W)
            Cf=(af[5]-af[0])/(W[5]-W[0]); Df=af[0]-W[0]*Cf
            print(f"    T={T}: "+"  ".join(cells)+f"   h=D/C: MC {D/C:.4g} formula {Df/Cf:.4g}")
