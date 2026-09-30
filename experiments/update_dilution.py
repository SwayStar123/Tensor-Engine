"""Does a sign-like (Adam) update's action on the features dilute with independent positions?

One hidden layer h2 = W h1 (muP: W entries 1/sqrt(n), Adam LR ~ 1/n). After ONE Adam step
(= sign descent) on a batch of P inputs, measure the RMS change of W's output due to dW
alone, on the training inputs. Theory (hypothesis): ~ P_eff^(-1/2) for sign updates,
where P_eff counts independent inputs; SGD with a mean-reduced loss has no such factor
relative to its gradient. Correlated batches are made by repeating `P / distinct` copies.

    python -m experiments.update_dilution
"""
import torch

n, d, V = 1024, 32, 16
torch.manual_seed(0)
W_in = torch.randn(n, d, device="cuda") / d ** .5
W = torch.randn(n, n, device="cuda") / n ** .5
W_out = torch.randn(V, n, device="cuda") / n


def direct_change(P: int, distinct: int, opt: str) -> float:
    gen = torch.Generator(device="cuda").manual_seed(P * 7 + distinct)
    base = torch.randn(distinct, d, device="cuda", generator=gen)
    x = base.repeat(P // distinct, 1)
    y = torch.randint(0, V, (distinct,), device="cuda", generator=gen).repeat(P // distinct)
    h1 = torch.relu(x @ W_in.T)
    Wp = W.clone().requires_grad_()
    loss = torch.nn.functional.cross_entropy(torch.relu(h1 @ Wp.T) @ W_out.T, y)
    loss.backward()
    dW = -(1.0 / n) * Wp.grad.sign() if opt == "sign" else -1.0 * Wp.grad
    return (h1 @ dW.T).pow(2).mean().sqrt().item()


print("iid positions:        P     sign-update action   SGD action")
for P in [1, 4, 16, 64, 256, 1024]:
    print(f"{'':20s}{P:5d}   {direct_change(P, P, 'sign'):.4f}              {direct_change(P, P, 'sgd'):.5f}")
print("P = 1024, repeated:  distinct")
for k in [1024, 256, 64, 16, 4, 1]:
    print(f"{'':20s}{k:5d}   {direct_change(1024, k, 'sign'):.4f}              {direct_change(1024, k, 'sgd'):.5f}")
