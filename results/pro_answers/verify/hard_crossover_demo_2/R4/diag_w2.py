"""Why does the column-Gaussian premise miss on w2?  Per column k: Y_k = J[sign(G) e_k], Yhat_k = J[Uhat e_k] at h."""
import sys, math
src = open("joint.py").read().split("gnames = [nm for nm in params")[0]
sys.argv = ["joint.py", "dense", sys.argv[1], "16", "4", "128", sys.argv[2], "0", "none"]
exec(src)
def nrm(v, A):
    return float(torch.einsum("pn,nm,pm->", v, A, v))
for l in range(4):
    for leaf in ("w2", "wo"):
        nm = f"blocks.{l}.{'mlp' if leaf != 'wo' else 'mixer'}.{leaf}.weight"
        G = grads[nm]
        uh = uhat_rows(G)[0]
        m_, n_ = G.shape
        sY = sYh = 0.0
        tot = torch.zeros(P, n, dtype=torch.float64); toth = torch.zeros(P, n, dtype=torch.float64)
        for k in range(n_):
            d = torch.zeros_like(G); d[:, k] = torch.sign(G[:, k])
            a = jvp(nm, d)[-1]
            d = torch.zeros_like(G); d[:, k] = uh[:, k]
            b = jvp(nm, d)[-1]
            sY += nrm(a, A_F); sYh += nrm(b, A_F); tot += a; toth += b
        kurt = float(((G / G.std(1, keepdim=True)) ** 4).mean())
        gain = float((G.abs().mean(1) / G.std(1)).mean())
        print(f"{nm}: |f|^2 {nrm(tot, A_F):.4g} |t|^2 {nrm(toth, A_F):.4g} sum_k|Y_k|^2 {sY:.4g} sum_k|Yhat_k|^2 {sYh:.4g} "
              f"=> coherent f {nrm(tot, A_F)-sY:.4g} t {nrm(toth, A_F)-sYh:.4g} | row kurtosis of G {kurt:.2f}, E|G|/sd {gain:.3f} (Gauss {math.sqrt(C):.3f})", flush=True)
