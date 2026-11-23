"""The reference law (astra (1), sol (3)) against P400's refereed T = 1 recursion (PR #383's
`tests/relu_sign_recursion.py::rho_1`, path given as argv[1]): at e1 = 0 (W_a frozen) and c = a / L -> 0 the
recursion must give the sign-step reference e2^2 / (pi s2^2 + e2^2), at every depth. Control: e1 > 0 or a = O(1)."""
import importlib.util
import sys
from math import pi

spec = importlib.util.spec_from_file_location("recursion", sys.argv[1])
recursion = importlib.util.module_from_spec(spec)
spec.loader.exec_module(recursion)
S1, S2, E2, Q0 = 1.2, 1.0, 7 / 13, 1.0
print(f"reference e2^2 / (pi s2^2 + e2^2) = {E2 ** 2 / (pi * S2 ** 2 + E2 ** 2):.6f}")
for L in (4, 64):
    for a, e1 in ((1e-4, 0.0), (1e-2, 0.0), (1.0, 0.0), (1e-4, 5 / 12), (L ** 0.5, 5 / 12)):
        print(f"L={L:2d} a={a:<8.4g} e1={e1:.3f}: recursion rho_1 = {recursion.rho_1(L, a / L, S1, S2, e1, E2, Q0):.6f}")
