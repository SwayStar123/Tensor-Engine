"""Part 0 (PREREG.md): the mean of P routed uses' stack gradients, coherent vs incoherent, against one use's RMS."""
import numpy as np

K, P, D, SEEDS, SIZES = 2, 512, 64, 6, (4, 8, 16, 32, 64)


def ratios(n: int, coherence: float, seed: int) -> tuple[float, int]:
    """RMS(mean over positions) / RMS(one use) over the (n, D) stack, and the violations of
    ||mean_p g_{p,e}|| <= (P_e / P) max_p ||g_{p,e}||."""
    rng = np.random.default_rng(seed)
    direction = rng.standard_normal((n, D))
    selected = np.zeros((P, n), dtype=bool)
    for p in range(P):
        selected[p, rng.choice(n, K, replace=False)] = True
    noise = rng.standard_normal((P, n, D))
    g = selected[:, :, None] * (coherence * direction[None] + (1 - coherence) * noise)
    mean = g.mean(0)
    one_use = np.sqrt((g ** 2).mean())           # RMS over positions and the stack: a sqrt(k/n)
    block_norms = np.linalg.norm(g, axis=2)
    bound = selected.mean(0) * block_norms.max(0)
    violations = int((np.linalg.norm(mean, axis=1) > bound * (1 + 1e-12)).sum())
    return float(np.sqrt((mean ** 2).mean()) / one_use), violations


def main() -> None:
    for label, coherence in (("coherent c=1", 1.0), ("incoherent c=0", 0.0)):
        rows, violations = [], 0
        for n in SIZES:
            found = [ratios(n, coherence, seed) for seed in range(SEEDS)]
            violations += sum(v for _, v in found)
            rows.append(np.mean([r for r, _ in found]))
        slope = np.polyfit(np.log(SIZES), np.log(rows), 1)[0]
        print(label)
        for n, r in zip(SIZES, rows):
            print(f"  N={n:3d}  mean/one-use={r:.4f}  sqrt(k/N)={np.sqrt(K / n):.4f}  P^-1/2={P ** -0.5:.4f}")
        print(f"  slope along N: {slope:+.3f}   bound violations: {violations}")


if __name__ == "__main__":
    main()
