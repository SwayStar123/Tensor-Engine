"""C6: E[T1 | U, R0] = 0 exactly (rows of W iid given the rest). T1 over many fresh W, several fixed (U, R0)."""
import numpy as np
rng = np.random.default_rng(11)
n, t, reps = 1000, 0.85, 4000
for trial in range(4):
    x = np.maximum(rng.normal(size=n), 0)
    v1 = np.sign(rng.normal(size=n) + t * (x > 0))
    z = []
    for _ in range(reps):
        u = np.maximum(rng.normal(0, 1 / np.sqrt(n), (n, n)) @ x, 0)
        z.append(v1 @ (u - u.mean()) / n)
    z = np.array(z)
    print(f'trial {trial}: mean T1 = {z.mean():+.2e} +- {z.std() / np.sqrt(reps):.1e}  (sd T1 = {z.std():.2e})')
