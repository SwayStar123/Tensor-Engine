"""Theorem 9 exact-integer midpoint certificate, verbatim from the answer (sec 7); the asserts are its claims."""
from math import isqrt

Q, N = 10**16, 10**6

def up(a, b):
    return -((-a) // b)

def add(x, y):
    return (x[0] + y[0], x[1] + y[1])

def neg(x):
    return (-x[1], -x[0])

def mul(x, y):
    z = [a * b for a in x for b in y]
    return (min(z) // Q, up(max(z), Q))

def div(x, y):
    assert y[0] > 0
    z = [(Q * a, b) for a in x for b in y]
    return (
        min(a // b for a, b in z),
        max(up(a, b) for a, b in z),
    )

def root(a, b):
    r = isqrt(a // b)
    return (r, r + (r * r * b < a))

a = (6889 * Q // 2000,) * 2
b = (-191 * Q // 40,) * 2
c = (4063 * Q // 2000,) * 2

def q(x):
    for _ in range(5):
        y = mul(x, x)
        x = mul(x, add(a, mul(y, add(b, mul(c, y)))))
    return x

k = root(Q * Q, 1000)
ir = root(Q * Q, 2)
slo = shi = 0

for i in range(N):
    t = (2 * i + 1) * (Q // (2 * N))
    tv = (t, t)

    at = mul(k, tv)
    bt = root(Q * Q - t * t, 1)
    den = root(2 * (1000 * Q * Q - 999 * t * t), 1000)

    xp = div(add(at, bt), den)
    xm = div(add(at, neg(bt)), den)

    f = mul(ir, add(q(xp), q(xm)))
    w = mul(mul(tv, tv), f)

    slo += w[0]
    shi += w[1]

assert slo == -17049044932901316156
assert shi == -17049044791075114912
print("certificate asserts hold")
