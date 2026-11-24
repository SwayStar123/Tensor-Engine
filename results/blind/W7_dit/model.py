import math

import torch
import torch.nn as nn
import torch.nn.functional as F

IMAGE = 8              # latent side (pixels)
PATCH = 2              # patch side: (IMAGE // PATCH) ** 2 = 16 tokens
CHANNELS = 4           # latent channels (input and predicted noise)
CLASSES = 10           # class labels
FREQ = 32              # size of the sinusoidal timestep features
MAX_PERIOD = 10000     # longest period of the sinusoidal timestep features
DIFFUSION_STEPS = 1000 # timesteps are integers in [0, DIFFUSION_STEPS)
MLP_RATIO = 4          # MLP hidden size = MLP_RATIO * width
LN_EPS = 1e-6
BATCH = 2


def _xavier_uniform(weight):
    """Uniform(-a, a) with a = sqrt(6 / (fan_in + fan_out)), on the weight viewed as (out, in)."""
    w = weight.view(weight.shape[0], -1)
    bound = math.sqrt(6.0 / (w.shape[0] + w.shape[1]))
    with torch.no_grad():
        w.uniform_(-bound, bound)


def _sincos_1d(dim, pos):
    omega = torch.arange(dim // 2, dtype=torch.float64) / (dim / 2.0)
    omega = 1.0 / 10000 ** omega
    out = pos.reshape(-1).double()[:, None] * omega[None, :]
    return torch.cat([torch.sin(out), torch.cos(out)], dim=1)


def sincos_2d(dim, grid_size):
    """Fixed 2-D sine-cosine position table, (grid_size ** 2, dim): half the features encode the column, half the row."""
    coords = torch.arange(grid_size, dtype=torch.float64)
    grid_w, grid_h = torch.meshgrid(coords, coords, indexing="xy")
    return torch.cat([_sincos_1d(dim // 2, grid_w), _sincos_1d(dim // 2, grid_h)], dim=1).float()


def modulate(x, shift, scale):
    return x * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)


class TimestepEmbedder(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(FREQ, width), nn.SiLU(), nn.Linear(width, width))

    def forward(self, t):
        half = FREQ // 2
        freqs = torch.exp(-math.log(MAX_PERIOD) * torch.arange(0, half, dtype=torch.float32) / half)
        args = t[:, None].float() * freqs[None]
        return self.mlp(torch.cat([torch.cos(args), torch.sin(args)], dim=-1))


class Attention(nn.Module):
    """Multi-head self-attention: a fused q / k / v projection (in_proj_weight, 3 x width rows, with bias), per head
    softmax(q k^T / sqrt(head_dim)) v with head_dim = width / heads, and an output projection (out_proj, with bias)."""

    def __init__(self, width, heads):
        super().__init__()
        self.mha = nn.MultiheadAttention(width, heads, batch_first=True)

    def forward(self, x):
        return self.mha(x, x, x, need_weights=False)[0]


class Mlp(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.fc1 = nn.Linear(width, MLP_RATIO * width)
        self.fc2 = nn.Linear(MLP_RATIO * width, width)

    def forward(self, x):
        return self.fc2(F.gelu(self.fc1(x), approximate="tanh"))


class DiTBlock(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        self.norm1 = nn.LayerNorm(width, elementwise_affine=False, eps=LN_EPS)
        self.attn = Attention(width, heads)
        self.norm2 = nn.LayerNorm(width, elementwise_affine=False, eps=LN_EPS)
        self.mlp = Mlp(width)
        self.adaLN_modulation = nn.Sequential(nn.SiLU(), nn.Linear(width, 6 * width))

    def forward(self, x, c):
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.adaLN_modulation(c).chunk(6, dim=1)
        x = x + gate_msa.unsqueeze(1) * self.attn(modulate(self.norm1(x), shift_msa, scale_msa))
        x = x + gate_mlp.unsqueeze(1) * self.mlp(modulate(self.norm2(x), shift_mlp, scale_mlp))
        return x


class FinalLayer(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.norm_final = nn.LayerNorm(width, elementwise_affine=False, eps=LN_EPS)
        self.linear = nn.Linear(width, PATCH * PATCH * CHANNELS)
        self.adaLN_modulation = nn.Sequential(nn.SiLU(), nn.Linear(width, 2 * width))

    def forward(self, x, c):
        shift, scale = self.adaLN_modulation(c).chunk(2, dim=1)
        return self.linear(modulate(self.norm_final(x), shift, scale))


class Model(nn.Module):
    """Class-conditional DiT predicting the noise added to a latent image at timestep t."""

    def __init__(self, width=32, depth=1, heads=2):
        super().__init__()
        grid = IMAGE // PATCH
        self.x_embedder = nn.Conv2d(CHANNELS, width, PATCH, stride=PATCH)
        self.t_embedder = TimestepEmbedder(width)
        self.y_embedder = nn.Embedding(CLASSES, width)
        self.pos_embed = nn.Parameter(sincos_2d(width, grid).unsqueeze(0), requires_grad=False)
        self.blocks = nn.ModuleList(DiTBlock(width, heads) for _ in range(depth))
        self.final_layer = FinalLayer(width)
        self.reset_parameters()

    def reset_parameters(self):
        for module in self.modules():
            if isinstance(module, (nn.Linear, nn.Conv2d)):
                _xavier_uniform(module.weight)
                nn.init.zeros_(module.bias)
            elif isinstance(module, nn.MultiheadAttention):          # the fused q / k / v projection, (3 width, width)
                _xavier_uniform(module.in_proj_weight)
                nn.init.zeros_(module.in_proj_bias)
        with torch.no_grad():
            self.y_embedder.weight.normal_(0.0, 0.02)
            self.t_embedder.mlp[0].weight.normal_(0.0, 0.02)
            self.t_embedder.mlp[2].weight.normal_(0.0, 0.02)
        for block in self.blocks:
            nn.init.zeros_(block.adaLN_modulation[-1].weight)
            nn.init.zeros_(block.adaLN_modulation[-1].bias)
        nn.init.zeros_(self.final_layer.adaLN_modulation[-1].weight)
        nn.init.zeros_(self.final_layer.adaLN_modulation[-1].bias)
        nn.init.zeros_(self.final_layer.linear.weight)
        nn.init.zeros_(self.final_layer.linear.bias)

    def forward(self, x, t, y):
        """x: noised latent (B, CHANNELS, IMAGE, IMAGE); t: integer timesteps (B,); y: class labels (B,).
        Returns the predicted noise per patch, (B, tokens, PATCH * PATCH * CHANNELS), in `patchify`'s layout."""
        x = self.x_embedder(x).flatten(2).transpose(1, 2) + self.pos_embed
        c = self.t_embedder(t) + self.y_embedder(y)
        for block in self.blocks:
            x = block(x, c)
        return self.final_layer(x, c)


def patchify(image):
    """(B, CHANNELS, IMAGE, IMAGE) -> (B, tokens, PATCH * PATCH * CHANNELS); token order row-major over the patch grid
    (as x_embedder's), each patch's values ordered (row in patch, column in patch, channel)."""
    g = IMAGE // PATCH
    x = image.reshape(image.shape[0], CHANNELS, g, PATCH, g, PATCH)
    return torch.einsum("nchpwq->nhwpqc", x).reshape(image.shape[0], g * g, PATCH * PATCH * CHANNELS)


def training_batch(batch=BATCH):
    """A noise-prediction training example: (x_t, t, y) and the target, the added noise in `patchify`'s layout."""
    x0 = torch.randn(batch, CHANNELS, IMAGE, IMAGE)
    noise = torch.randn_like(x0)
    t = torch.randint(0, DIFFUSION_STEPS, (batch,))
    alpha_bar = torch.cumprod(1 - torch.linspace(1e-4, 0.02, DIFFUSION_STEPS), dim=0)    # linear beta schedule
    a = alpha_bar[t].view(-1, 1, 1, 1)
    x_t = a.sqrt() * x0 + (1 - a).sqrt() * noise
    return (x_t, t, torch.randint(0, CLASSES, (batch,))), patchify(noise)


if __name__ == "__main__":
    torch.manual_seed(0)
    model = Model(width=32, depth=2, heads=2)
    for name, p in model.named_parameters():
        print(f"{name:40s} {tuple(p.shape)!s:14s} init std={p.detach().std().item():.4f} trained={p.requires_grad}")
    (x_t, t, y), target = training_batch()
    with torch.no_grad():                          # move off the zero init so every gradient is exercised
        for p in model.parameters():
            if p.requires_grad:
                p.add_(0.01 * torch.randn_like(p))
    prediction = model(x_t, t, y)
    assert prediction.shape == target.shape
    F.mse_loss(prediction, target).backward()
    assert all(p.grad is not None and p.grad.norm() > 0 for p in model.parameters() if p.requires_grad)
    print("loss", F.mse_loss(prediction, target).item())
