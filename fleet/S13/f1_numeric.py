"""F1 numeric: the init gradient of a pre-stream branch read by every block's residual, along depth (width fixed)."""
import torch
torch.manual_seed(0)
d, vocab, B = 256, 64, 32
for L in (4, 16, 64, 256):
    rms = []
    for seed in range(3):
        torch.manual_seed(seed)
        emb, up, down = (torch.randn(vocab, d), torch.randn(d, d) / d ** 0.5, torch.randn(d, d) / d ** 0.5)
        head = torch.randn(d, vocab) / d
        tok = torch.randint(vocab, (B,))
        x = emb[tok]
        pre = x / x.pow(2).mean(-1, keepdim=True).sqrt()
        branch = (torch.relu(pre @ up) @ down).requires_grad_()
        X = x
        for _ in range(L):
            X = X + branch / L                      # the derived factor L^-1 (identical writes)
        y = X / X.pow(2).mean(-1, keepdim=True).sqrt()
        loss = torch.nn.functional.cross_entropy(y @ head, tok)
        g, = torch.autograd.grad(loss, branch)
        rms.append(g.pow(2).mean().sqrt().item())
    print(f"L={L:4d} rms grad of the branch = {sum(rms) / 3:.3e}")
print("expected: flat in L (L^0); engine eps_gradient of U_down reads L^(-1/2)")
