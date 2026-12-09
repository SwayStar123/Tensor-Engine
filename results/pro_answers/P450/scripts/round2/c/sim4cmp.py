# T1c sim4 configuration (relu, test input corr 0.3, c = E[x_u] dynamics, c0 = E[1[x_u>0] x(xi)] readout of the mean):
# exact limit and Theorem M expansion, against T1c's measured mean/t^2 (sign 0.124/0.107/0.077, Adam 0.069/0.054/0.034).
from math import sqrt, pi, log
from limit import m2_exact
from asym import predict
a, c0, s = 1 / sqrt(2 * pi), 1.3 / (2 * sqrt(2 * pi)), 1 / sqrt(2)
for kind, beta in (("sign", (0.9, 0.999)), ("adam", (0.9, 0.999))):
    L, M, info = predict("relu", kind, s=s, b=1.0, c=a, c0=c0, beta=beta)
    print(kind, "L=%.5f M=%.5f" % (L, M))
    for t in (0.25, 0.5, 1.0, 0.01, 0.001):
        m, chi1 = m2_exact(t, "relu", kind, s=s, b=1.0, c=a, c0=c0, beta=beta)
        print("  t=%g exact m2/t^2=%.5f  expansion=%.5f  chi1=%.4f" % (t, m / t**2, L * log(1 / t) + M, chi1))
