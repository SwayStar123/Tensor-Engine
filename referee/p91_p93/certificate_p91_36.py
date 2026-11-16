"""P91 (36): the answer's exact-integer certificate, verbatim, plus the (47) enclosure by the same recurrence."""
from math import prod

def mul(a, b):
    out = [0] * (len(a) + len(b) - 1)
    for i, x in enumerate(a):
        for j, y in enumerate(b):
            out[i + j] += x * y
    return out

# Invariant: p^{circ k}(t) = t * Q(t*t) / D.
Q, D = [1], 1

for _ in range(5):
    Q2 = mul(Q, Q)
    Q3 = mul(Q2, Q)
    Q5 = mul(Q3, Q2)

    new_Q = [4063 * x for x in ([0, 0] + Q5)]
    for i, x in enumerate(Q3):
        new_Q[i + 1] -= 9550 * D**2 * x
    for i, x in enumerate(Q):
        new_Q[i] += 6889 * D**4 * x

    Q, D = new_Q, 2000 * D**5

N = len(Q) - 1
assert N == 1562
assert D == 2000**781

# Common denominator for all beta moments and b-recurrences.
Lmom = (1 << N) * prod(range(512, 512 + N))

mu = Lmom
beta = Lmom
numerator = Q[0] * beta

for k in range(1, N + 1):
    assert (mu * (256 + k - 1)) % (512 + k - 1) == 0
    mu = mu * (256 + k - 1) // (512 + k - 1)

    assert beta % 2 == 0
    beta = beta // 2 + mu
    numerator += Q[k] * beta

denominator = D * Lmom

assert -75529 * denominator < 10**6 * numerator
assert 10**6 * numerator < -75528 * denominator

# A tighter, optional enclosure.
assert (10**12 * numerator) // denominator == -75528783639

# (47): h'(1/2) = (1/D) sum_k (k+1) Q_k 2^-k
num47 = sum((k + 1) * Qk * 2 ** (N - k) for k, Qk in enumerate(Q))
den47 = D * 2 ** N
assert -156672 * den47 < 10 ** 6 * num47 < -156670 * den47
print("certificate (36) and (47) asserts hold; E F(T)*1e12 floor =", (10 ** 12 * numerator) // denominator)
