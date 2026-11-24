# guess the definition of c_32 (not given in the claims): candidates under 32 i.i.d. chi^2_64 norms
import torch, math
torch.set_num_threads(1)
g = torch.Generator().manual_seed(3)
n = 400000
x = torch.distributions.Chi2(64).sample((n, 32))
for name, v in {"E max 64/|k|^2": (64 / x).max(1).values, "E max 8/|k|": (8 / x.sqrt()).max(1).values,
                "E max (8/|k|)^2 ... sqrt E max^2": ((64 / x).max(1).values),
                "E 64/|k|^2 (single)": 64 / x[:, 0], "E max 64/|k|^2 over 32, squared mean sqrt": ((64 / x).max(1).values ** 2)}.items():
    print(name, v.mean().item())
print("sqrt E[max 64/|k|^2 ^2]", ((64 / x).max(1).values ** 2).mean().sqrt().item())
