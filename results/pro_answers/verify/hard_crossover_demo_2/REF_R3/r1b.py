import sys, numpy as np, warnings
warnings.filterwarnings('ignore')
sys.path.insert(0, '../R3')
from lap import ratio_general
from r1_a1_lib import exact
rng = np.random.default_rng(7)
def rpsd(K, r):
    X = rng.standard_normal((K, r)) * rng.exponential(1, r); return X@X.T
for (K, rs, rg) in [(10,1,10),(10,2,10),(10,2,3),(8,5,8),(12,12,4),(15,3,15),(6,1,2),(30,1,30)]:
    S, G = rpsd(K, rs), rpsd(K, rg)
    a, b = ratio_general(S, G), exact(S, G)[0]
    print(f"K={K} rS={rs} rG={rg}: author lap.py {a:.7f}  referee quad {b:.7f}  rel {(a-b)/b:+.1e}")
