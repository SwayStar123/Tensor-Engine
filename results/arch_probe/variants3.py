import sys, math, traceback
sys.path.insert(0, "results/arch_probe"); sys.path.insert(0, ".")
import torch, torch.nn as nn, torch.nn.functional as F
import models as M
from tryit import try_
from tensor_engine import torch_ops as ops, trace
tok = lambda _m: (torch.randint(0, M.V, (2, M.T)),)
seqf = lambda _m: (torch.randn(2, M.T, 6),)
img8 = lambda _m: (torch.randn(2, 3, 8, 8),)
L = {"tokens": "BT"}; X = {"x": "BTF"}

print("== delta_rule: growing head_dim (heads fixed) vs fixed head_dim (heads grow)")
class DR(nn.Module):
    def __init__(s, w, erase, decay, fixed_dk):
        super().__init__(); s.dk = 4 if fixed_dk else w // 2; s.h = w // s.dk; s.erase, s.decay = erase, decay
        s.q, s.k, s.v, s.o = (nn.Linear(w, w, bias=False) for _ in range(4)); s.b = nn.Linear(w, s.h, bias=False); s.g = nn.Linear(w, w, bias=False)
    def forward(s, x):
        B, T, _ = x.shape; sh = (B, T, s.h, s.dk)
        q, k, v = s.q(x).view(sh), F.normalize(s.k(x).view(sh), dim=-1), s.v(x).view(sh)
        beta = torch.sigmoid(s.b(x)) if s.erase else None
        dec = torch.sigmoid(s.g(x)).view(sh) if s.decay else None
        return s.o(ops.delta_rule(q, k, v, dec, beta, erase=s.erase).reshape(B, T, -1))
for fixed in (False, True):
    for name, e, d in (("GLA (erase=False, decay)", False, True), ("DeltaNet (erase, beta)", True, False), ("Gated DeltaNet", True, True)):
        try_(f"{name}, dk {'fixed 4' if fixed else 'grows'}", lambda w, e=e, d=d, fixed=fixed: M.TokenLM(w, DR(w, e, d, fixed)), tok, L)

print("== crash tracebacks")
def tb(label, build, example, layouts):
    try:
        trace(build, example, (8, 16), layouts)
    except Exception as e:
        fr = [f for f in traceback.extract_tb(e.__traceback__) if "tensor_engine" in f.filename][-1]
        print(f"{label}: {type(e).__name__}: {e}  @ {fr.filename.split('Tensor-Engine/')[-1]}:{fr.lineno} in {fr.name}")
class Cell(nn.Module):
    def __init__(s, w):
        super().__init__(); s.inp = nn.Linear(6, w); s.wx = nn.Linear(w, w); s.wh = nn.Linear(w, w, bias=False); s.h0 = nn.Parameter(torch.zeros(w)); s.head = nn.Linear(w, 2)
    def forward(s, x):
        x = s.inp(x); h = s.h0.expand(x.shape[0], -1)
        for t in range(M.T): h = torch.tanh(s.wx(x[:, t]) + s.wh(h))
        return s.head(h)
tb("RNN cell, learned h0 param, last state", lambda w: Cell(w), seqf, X)
class Perc(nn.Module):
    def __init__(s, w):
        super().__init__(); s.inp = nn.Linear(6, w); s.lat = nn.Parameter(torch.randn(M.LAT, w)); s.head = nn.Linear(w, 4)
    def forward(s, x):
        b = x.shape[0]; lat = s.lat.unsqueeze(0).expand(b, -1, -1)
        return s.head((lat + s.inp(x).mean(1, keepdim=True)).mean(1))
tb("(L,W) latent parameter expanded over batch", lambda w: Perc(w), seqf, X)
class LatOnly(nn.Module):
    def __init__(s, w):
        super().__init__(); s.inp = nn.Linear(6, w); s.lat = nn.Parameter(torch.randn(M.T, w)); s.head = nn.Linear(w, 4)
    def forward(s, x): return s.head(s.inp(x) + s.lat)
tb("learned position-embedding parameter (T,W) added to a (B,T,W) activation", lambda w: LatOnly(w), seqf, X)
tb("nn.LSTM", lambda w: M.SeqRNN(w, "lstm"), seqf, X)
tb("nn.GRU", lambda w: M.SeqRNN(w, "gru"), seqf, X)
class Chunk(nn.Module):
    def __init__(s, w):
        super().__init__(); s.inp = nn.Linear(6, w); s.wx = nn.Linear(w, 4 * w); s.head = nn.Linear(w, 2)
    def forward(s, x):
        i, f, g, o = s.wx(s.inp(x)).chunk(4, -1); return s.head(i * f + g * o)
tb("chunk(4) on (B,F) (no positions)", lambda w: Chunk(w), lambda _m: (torch.randn(2, 6),), {"x": "BF"})
tb("chunk(4) on (B,T,F)", lambda w: Chunk(w), seqf, X)

print("== gain / layer-scale minimal forms")
class G(nn.Module):
    def __init__(s, w, form):
        super().__init__(); s.form = form; s.c = nn.Conv2d(3, w, 2, stride=2); s.g = nn.Parameter(torch.ones(w)); s.head = nn.Linear(w, 4)
    def forward(s, x):
        h = s.c(x)
        if s.form == "nchw_view": h = h * s.g.view(1, -1, 1, 1)
        elif s.form == "nhwc": h = (h.permute(0, 2, 3, 1) * s.g).permute(0, 3, 1, 2)
        elif s.form == "pooled": return s.head(h.mean((2, 3)) * s.g)
        elif s.form == "none": pass
        return s.head(h.mean((2, 3)))
for form in ("none", "nchw_view", "nhwc", "pooled"):
    try_(f"conv -> gain ({form}) -> mean -> head", lambda w, form=form: G(w, form), img8, {"x": "BCHW"})
class G2(nn.Module):
    def __init__(s, w, form):
        super().__init__(); s.form = form; s.l = nn.Linear(6, w); s.g = nn.Parameter(torch.ones(w)); s.head = nn.Linear(w, 4)
    def forward(s, x):
        h = s.l(x); h = h * s.g if s.form == "mul" else h * s.g.view(1, 1, -1)
        return s.head(h.mean(1))
try_("token model: linear -> * gamma(F) -> head", lambda w: G2(w, "mul"), seqf, X)
try_("token model: linear -> * gamma.view(1,1,-1)", lambda w: G2(w, "view"), seqf, X)
class G3(nn.Module):
    def __init__(s, w):
        super().__init__(); s.l = nn.Linear(6, w); s.g = nn.Parameter(1e-6 * torch.ones(w)); s.head = nn.Linear(w, 4)
    def forward(s, x):
        h = s.l(x); return s.head(h + h * s.g)
try_("token model residual layer-scale h + h*gamma, gamma init 1e-6", lambda w: G3(w), seqf, X)

print("== 7 HF DeepseekV3 (dense layer 0): kv_lora_rank growing vs fixed")
import transformers
def mk(qr, kvr):
    def b(w):
        cfg = transformers.DeepseekV3Config(vocab_size=M.V, hidden_size=w, intermediate_size=2*w, moe_intermediate_size=w, num_hidden_layers=1,
            num_attention_heads=2, num_key_value_heads=2, q_lora_rank=qr(w), kv_lora_rank=kvr(w), qk_nope_head_dim=4, qk_rope_head_dim=4, v_head_dim=4,
            n_routed_experts=2, num_experts_per_tok=1, n_group=1, topk_group=1, first_k_dense_replace=1, max_position_embeddings=8, attention_dropout=0.0)
        return M.HFTokens(transformers.DeepseekV3ForCausalLM(cfg))
    return b
try_("HF DeepseekV3, kv_lora_rank fixed 8, q_lora = w/2", mk(lambda w: w//2, lambda w: 8), tok, L)
try_("HF DeepseekV3, kv_lora_rank = w/2 (grows)", mk(lambda w: w//2, lambda w: w//2), tok, L)
try_("HF DeepseekV3, kv_lora_rank = 2w (grows)", mk(lambda w: w//2, lambda w: 2*w), tok, L)
