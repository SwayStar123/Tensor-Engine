"""Claims (6.5) triple-integral E sqrt(Q2), (6.6) bracket, and a <= Q2 <= 1."""
import sys
sys.path.insert(0, '.')
import routing_common as rc
from routing_common import *

CFG = [(8, 2, 1.0), (16, 1, 2.0), (16, 4, 0.5), (64, 2, 1.5), (5, 5, 1.0), (32, 8, 3.0), (5, 4, 1.0)]
ND = 4_000_000
for (N, k, sg) in CFG:
    Es = EsqrtQ2(N, k, sg)
    Es_fine = EsqrtQ2(N, k, sg, ds=0.1, du=0.25, ng=8)
    EQ2 = M([2], [], N, k, sg)
    a = k / N ** 2

    def fn(rng, z, p, m):
        Q2 = np.sum(np.where(m, p ** 2, 0), 1)
        return {'s': np.sqrt(Q2), 'minQ': Q2, 'ratio': Q2 / a}
    acc = mc_run(N, k, sg, ND, fn, seed=3)
    mean, se = acc.get('s')
    print(f"--- ({N},{k},{sg}) quadrature refinement: {Es:.10f} vs finer {Es_fine:.10f} (rel diff {abs(Es-Es_fine)/Es:.1e})")
    check(f"6.5 E sqrtQ2 ({N},{k},{sg})", Es, mean, se,
          controls=[('sqrt(EQ2) (Jensen)', math.sqrt(EQ2)), ('drop u-term: E Q2 itself', EQ2)])
    lo = (EQ2 + math.sqrt(a)) / (1 + math.sqrt(a))
    hi = math.sqrt(EQ2)
    ok = lo <= Es <= hi
    rc.FAILS += 0 if ok else 1
    print(f"{'PASS' if ok else 'FAIL'} 6.6 bracket ({N},{k},{sg}): lo={lo:.8f} <= E sqrtQ2={Es:.8f} <= hi={hi:.8f}")
    # a <= Q2 <= 1 : min over draws
    minratio = acc.get('ratio')
    # rerun to get min Q2/a and max Q2
    mn, mx = 1e9, 0
    for rng, z in mc_chunks(N, sg, 500_000, 100_000, 99):
        p = softmax(z)
        Q2 = np.sum(np.where(topk_mask(z, k), p ** 2, 0), 1)
        mn, mx = min(mn, float(np.min(Q2 / a))), max(mx, float(Q2.max()))
    ok = mn >= 1 - 1e-12 and mx <= 1
    rc.FAILS += 0 if ok else 1
    print(f"{'PASS' if ok else 'FAIL'} a<=Q2<=1: min Q2/a over 5e5 draws={mn:.6f} (>=1 needed), max Q2={mx:.6f}")
# proof of a<=Q2: Q2 >= (sum_sel p)^2/k >= (k/N)^2/k = k/N^2 ; check the two steps numerically and equality at equal logits
z = np.zeros((1, 8)); p = softmax(z)
print('equal logits N=8,k=2: Q2 =', float(np.sum(p[:, :2] ** 2)), ' a =', 2 / 64, '(equality)')
# adversarial draws: very large sigma
rng = np.random.default_rng(1)
worst = 1e9
for sg in (0.01, 0.1, 5, 20):
    for N, k in ((8, 2), (30, 7), (4, 4)):
        z = rng.standard_normal((200000, N)) * sg
        p = softmax(z); Q2 = np.sum(np.where(topk_mask(z, k), p ** 2, 0), 1)
        worst = min(worst, float((Q2 / (k / N ** 2)).min()))
rc.FAILS += 0 if worst >= 1 - 1e-12 else 1
print(f"{'PASS' if worst >= 1 - 1e-12 else 'FAIL'} adversarial min Q2/a over sigma in {{0.01,0.1,5,20}}: {worst:.8f}")
print(f"FAILS: {rc.FAILS}")
