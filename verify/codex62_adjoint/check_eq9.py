"""sol eq. (9): I(rho) / I(cross block = 0) must lie in [e^-b, e^b]."""
from fractions import Fraction as Fr
import numpy as np
from common import *

t, s = 7, 6
for name, K in (("tok2", token_gram([0, 1, 0, 0, 1, 1, 0, 1])), ("tok3", token_gram([0, 1, 0, 2, 1, 0, 2, 1]))):
    for qq in (8, 26):
        for rho in (Fr(1, 2), Fr(-1, 4), Fr(1, 100)):
            G = gamma(K, t, s, Fr(qq), Fr(qq), rho * qq)
            G0 = [[g if (i < t) == (j < t) else Fr(0) for j, g in enumerate(row)] for i, row in enumerate(G)]
            A, Gf = factor(G)
            A0, _ = factor(G0)
            B = Gf[:t, t:]
            b = 4 * np.abs(B[:, None, :, None] - B[:, None, None, :] - B[None, :, :, None] + B[None, :, None, :]).max()
            n = 120 if A.shape[1] == 2 else 40
            for idx in [(6, 6, 5, 5), (0, 1, 2, 3)]:
                I1, I0 = truth_gh(A, t, s, idx, n), truth_gh(A0, t, s, idx, n)
                print(f"{name} |q|2={qq} rho={rho} idx={idx} log(I/I0)={np.log(I1 / I0):+.4f} b={b:.4f} ok={abs(np.log(I1 / I0)) <= b}")
