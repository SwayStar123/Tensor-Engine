"""4.1: mean divergence vs infinite-variance (unconditional MC) thresholds from the single-row maximiser s1 = max_u Q_tt var_u."""
import math
from common import check, summary
for T, s1 in ((8, 0.7760), (32, 0.9600), (256, 0.9960)):
    rm = math.ceil(8 / math.sqrt(s1)); rv = math.ceil(4 / math.sqrt(s1))
    print(f"T={T}: lam(r)=r^2 s1/64: mean diverges r>={rm}; infinite-variance (4 lam>=1, plain MC of the moment unusable) r>={rv}")
    check(f"4.1 thresholds T={T}", (rm - 1) ** 2 * s1 / 64 < 1 <= rm ** 2 * s1 / 64 and (rv - 1) ** 2 * s1 / 16 < 1 <= rv ** 2 * s1 / 16, f"r_mean={rm}, r_var={rv}")
summary()
