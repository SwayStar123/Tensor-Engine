"""Check: peff.readings (from G = X'X, Z = X'D) equals release_shape's split-half and first_step's plug-in per row."""
import torch
from peff import readings
torch.manual_seed(0)
T, n, m = 300, 64, 40
X = torch.randn(T, n, dtype=torch.float64) @ torch.randn(n, n, dtype=torch.float64); D = torch.randn(T, m, dtype=torch.float64)
half = torch.randperm(n); a, b = X[:, half[:n // 2]], X[:, half[n // 2:]]
S1D, S2D, SD = a @ (a.T @ D) / a.shape[1], b @ (b.T @ D) / b.shape[1], X @ (X.T @ D) / n
sp, w, pl = readings(X.T @ X, X.T @ D, half, n, T)
print(float((sp - (S1D * S2D).sum(0)).abs().max()), float((w - (D * SD).sum(0)).abs().max()), float((pl - (SD ** 2).sum(0)).abs().max()))
