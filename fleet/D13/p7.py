import torch, torch.nn.functional as Fn
from torch import nn
from harness import compare_post
def sc(s, w):
    s.t = nn.Parameter(torch.ones(()))
    s.gate = nn.Parameter(torch.zeros(()))
compare_post("identity/homog", {
 "id": lambda s, z: z,
 "relu": lambda s, z: torch.relu(z),
 "abs": lambda s, z: z.abs(),
 "h*sign": lambda s, z: z * torch.sign(z),
 "where-relu": lambda s, z: torch.where(z > 0, z, 0.0),
 "mask-mul": lambda s, z: z * (z > 0),
 "leaky": lambda s, z: Fn.leaky_relu(z, 0.1),
 "relu2": lambda s, z: torch.relu(z) + torch.relu(-z),
})
compare_post("bounded", {
 "tanh": lambda s, z: torch.tanh(z),
 "softcap": lambda s, z: 15 * torch.tanh(z / 15),
 "sigmoid-form": lambda s, z: 2 * torch.sigmoid(2 * z) - 1,
 "silu": lambda s, z: Fn.silu(z),
 "z*sig": lambda s, z: z * torch.sigmoid(z),
 "gelu": lambda s, z: Fn.gelu(z),
 "sigmoid": lambda s, z: torch.sigmoid(z),
 "sig-0.5": lambda s, z: torch.sigmoid(z) - 0.5,
 "exp": lambda s, z: torch.exp(z),
 "expm1": lambda s, z: torch.expm1(z),
 "exp-1": lambda s, z: torch.exp(z) - 1,
 "softplus": lambda s, z: Fn.softplus(z),
})
compare_post("square", {
 "z*z": lambda s, z: z * z,
 "pow2": lambda s, z: z ** 2,
 "square": lambda s, z: z.square(),
 "abs*abs": lambda s, z: z.abs() * z.abs(),
 "relu^2+relu(-)^2": lambda s, z: torch.relu(z) ** 2 + torch.relu(-z) ** 2,
 "cube": lambda s, z: z ** 3,
 "z*z*z": lambda s, z: z * z * z,
 "z*abs": lambda s, z: z * z.abs(),
})
compare_post("sign/STE", {
 "where-sign": lambda s, z: torch.where(z > 0, 1.0, -1.0),
 "2*(z>0)-1": lambda s, z: 2 * (z > 0).float() - 1,
 "STE sign": lambda s, z: z + (torch.sign(z) - z).detach(),
 "STE sign2": lambda s, z: torch.sign(z).detach() + z - z.detach(),
 "STE where": lambda s, z: z + (torch.where(z > 0, 1.0, -1.0) - z).detach(),
 "STE round": lambda s, z: z + (torch.round(z) - z).detach(),
 "STE round2": lambda s, z: torch.round(z).detach() + z - z.detach(),
 "STE round*4": lambda s, z: (lambda u: (u + (torch.round(u) - u).detach()) / 4)(z * 4),
 "STE tanh-sign": lambda s, z: torch.tanh(z) + (torch.sign(z) - torch.tanh(z)).detach(),
 "detach": lambda s, z: z.detach(),
})
compare_post("scalars", {
 "z*t": lambda s, z: z * s.t,
 "z*(1/t)": lambda s, z: z * (1 / s.t),
 "z*t**-1": lambda s, z: z * s.t ** -1,
 "z*t*t": lambda s, z: z * s.t * s.t,
 "z*t**2": lambda s, z: z * s.t ** 2,
 "z*t.square": lambda s, z: z * s.t.square(),
 "z*exp(g)": lambda s, z: z * torch.exp(s.gate),
 "z*sig(g)": lambda s, z: z * torch.sigmoid(s.gate),
 "z*2sig(g)": lambda s, z: z * (2 * torch.sigmoid(s.gate)),
 "z*softplus(g)": lambda s, z: z * Fn.softplus(s.gate),
 "z*t.abs": lambda s, z: z * s.t.abs(),
 "z*relu(t)": lambda s, z: z * torch.relu(s.t),
 "z*t.clamp(min=0)": lambda s, z: z * s.t.clamp(min=0),
 "z*sqrt(t)": lambda s, z: z * torch.sqrt(s.t),
 "z*t**0.5": lambda s, z: z * s.t ** 0.5,
 "tanh(z*t)": lambda s, z: torch.tanh(z * s.t),
 "tanh(z/exp(g))": lambda s, z: torch.tanh(z * torch.exp(-1.0 * s.gate)),
}, sc)
