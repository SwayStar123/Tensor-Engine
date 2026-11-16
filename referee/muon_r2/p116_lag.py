"""P116 (47)-(48): log(E x_K / x_0) for the raw-step Nesterov recursion (x' = x - a u, z = a h, m_{-1} = 0) against the
expansion -K[z/e + (beta^2/e^3 + 1/(2e^2)) z^2] + beta^2 z / e^2, with the remainder bound (48)."""
import math

for beta in (0.5, 0.9, 0.95):
    e = 1 - beta
    for frac in (0.01, 0.1, 1.0):
        z = frac * e * e / 8
        for K in (100, 1000, 10000):
            y, m = 1.0, 0.0
            for _ in range(K):
                u = (1 + beta) * y + beta * beta * m        # noise-free gradient h x = y, Nesterov u
                y, m = y - z * u, beta * m + y
            exact = math.log(y)
            approx = -K * (z / e + (beta ** 2 / e ** 3 + 1 / (2 * e * e)) * z * z) + beta ** 2 * z / e ** 2
            bound = 20 * K * z ** 3 / e ** 5 + 32 * z * z / e ** 4 + 5 * z / e ** 2 * math.exp(-K * e / math.sqrt(2))
            print(f"beta={beta} z={z:.2e} K={K}: exact {exact:+.6e} expansion {approx:+.6e} |err| {abs(exact - approx):.2e}"
                  f" bound {bound:.2e} ok={abs(exact - approx) <= bound}")
