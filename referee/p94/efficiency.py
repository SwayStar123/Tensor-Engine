"""Response tables for the run's 8x8 offset direction u (eps = 0), used by slope.py: the mean efficiency
L(a) = <F(a u), u> / (a j) and the noise ratio V(a) = E|Phi(a u + G) - F(a u)|^2 / E|Phi(G)|^2."""
import json
import sys

import numpy as np

from referee.p94.response import phi, response

if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 200_000
    u = np.random.default_rng(0).standard_normal((8, 8))
    u /= np.linalg.norm(u)
    amps = [0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0, 12.0, 16.0]
    mean, gain, se, j, _ = response(u, amps, n, 0.0, np.random.default_rng(2))
    g = np.random.default_rng(3).standard_normal((n, 8, 8))
    var0 = float((phi(g) ** 2).sum((1, 2)).mean())
    var = [float(((phi(a * u + g) - m) ** 2).sum((1, 2)).mean()) / var0 for a, m in zip(amps, mean)]
    print(json.dumps({"j": j, "a": [0.0] + amps, "L": [1.0] + [round(float(x / (a * j)), 4) for a, x in zip(amps, gain)],
                      "V": [1.0] + [round(x, 4) for x in var], "linear_fraction": round(j * j * 64 / var0, 4)}))
