import torch
from torch import nn

DATA_DIM = 16
LATENT_DIM = 4
EXPANSION = 2
INIT_STD = 0.02
KL_WEIGHT = 1.0
LOGVAR_BOUND = 5.0


class ResBlock(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.fc1 = nn.Linear(width, EXPANSION * width)
        self.fc2 = nn.Linear(EXPANSION * width, width)

    def forward(self, h):
        return h + self.fc2(torch.relu(self.fc1(self.norm(h))))


class Encoder(nn.Module):
    def __init__(self, width, depth):
        super().__init__()
        self.inp = nn.Linear(DATA_DIM, width)
        self.blocks = nn.ModuleList(ResBlock(width) for _ in range(depth))
        self.norm = nn.LayerNorm(width)
        self.mu = nn.Linear(width, LATENT_DIM)
        self.logvar = nn.Linear(width, LATENT_DIM)

    def forward(self, x):
        h = self.inp(x)
        for block in self.blocks:
            h = block(h)
        h = self.norm(h)
        return self.mu(h), self.logvar(h)


class Decoder(nn.Module):
    def __init__(self, width, depth):
        super().__init__()
        self.inp = nn.Linear(LATENT_DIM, width)
        self.blocks = nn.ModuleList(ResBlock(width) for _ in range(depth))
        self.norm = nn.LayerNorm(width)
        self.out = nn.Linear(width, DATA_DIM)

    def forward(self, z):
        h = self.inp(z)
        for block in self.blocks:
            h = block(h)
        return self.out(self.norm(h))


class VAE(nn.Module):
    def __init__(self, width=32, depth=1):
        super().__init__()
        self.encoder = Encoder(width, depth)
        self.decoder = Decoder(width, depth)
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, std=INIT_STD)
                nn.init.zeros_(module.bias)
            elif isinstance(module, nn.LayerNorm):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)

    def forward(self, x, noise):
        mu, raw_logvar = self.encoder(x)
        logvar = LOGVAR_BOUND * torch.tanh(raw_logvar / LOGVAR_BOUND)
        z = mu + torch.exp(0.5 * logvar) * noise
        recon = self.decoder(z)
        reconstruction = ((recon - x) ** 2).mean(-1)
        kl = -0.5 * (1 + logvar - mu ** 2 - torch.exp(logvar)).sum(-1)
        return reconstruction + KL_WEIGHT * kl


if __name__ == "__main__":
    torch.manual_seed(0)
    model = VAE(width=32, depth=2)
    x = torch.randn(8, DATA_DIM)
    loss = model(x, torch.randn(8, LATENT_DIM)).mean()
    loss.backward()
    print(f"loss {loss.item():.4f}, params {sum(p.numel() for p in model.parameters())}, "
          f"finite grads {all(torch.isfinite(p.grad).all() for p in model.parameters())}")
