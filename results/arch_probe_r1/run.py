"""R1 rerun at the final head, public user path.  python run.py <case> [--seeds=N] [--noconf] [--init]
Output goes to raw/<case>.txt (wrapper: `python run.py <case>` tees itself).

Models: probe_models.py (= results/arch_probe/models.py on branch cl-arch-probe, unchanged). Variants vs the probe:
 GNNNoAtt      GNN with the dead `att` parameter deleted (4a/4b); layout {"x": "TF"} (nodes = positions), "BF" for the refusal check.
 GATRuntime    probe GAT forward verbatim except `torch.zeros(NN_)` -> `h.new_zeros(h.shape[0])` (real F.leaky_relu(., 0.2) kept).
 GATLiteral    probe GAT verbatim (literal `torch.zeros(NN_)`): refusal-by-design check.
 CLIPLogits    probe CLIP forward returning the (B,B) logits `logit_scale.exp() * i @ t.t()` (no in-module loss).
 VAEExpStd     probe VAE forward returning the decoder output of mu + eps * exp(0.5 logvar), eps an input.
 SwinNoMask    probe SwinBlock forward with only the shifted-window additive mask line removed.
 timm ConvNeXt: models.timm_convnext (probe, default ls_init_value). timm Swin: probe config with img_size 16 / 8
               and drop_path_rate=0.0 passed explicitly (probe had img_size 8, default drop path 0.0).
Conformance: module_conformance(ratios=(1,2,4), ADAM, allow_unobservable=True [module-internal intermediates]), gated with
 validate.gate(checks, SMALL_SIZES); seeds 12, rerun at validate.powered_seeds(max need) if underpowered, cap 250.
"""
import math, os, re, sys, time, traceback
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import torch, torch.nn as nn, torch.nn.functional as F
import probe_models as M
from tensor_engine import ADAM, MUON, derive_for, format_table, lint, parameterize, trace, validate
CAP = 250

class CLIPLogits(M.CLIP):
    def forward(self, image, tokens):
        i = F.normalize(self.img(image), dim=-1)
        t = F.normalize(self.txt(self.emb(tokens).mean(1)), dim=-1)
        return self.logit_scale.exp() * i @ t.t()

class GNNNoAtt(M.GNN):
    def __init__(self, w, kind):
        super().__init__(w, kind)
        del self.att

class GATLiteral(M.GNN):
    def __init__(self, w):
        super().__init__(w, "gat")

class GATRuntime(M.GNN):
    def __init__(self, w):
        super().__init__(w, "gat")
    def forward(self, x):
        src, dst = self.edge_index
        h = self.lin(x)
        e = F.leaky_relu((h[src] * self.att[0]).sum(-1) + (h[dst] * self.att[1]).sum(-1), 0.2)
        ex = torch.exp(e)
        denom = h.new_zeros(h.shape[0]).index_add_(0, dst, ex)
        alpha = ex / denom[dst]
        out = torch.zeros_like(h).index_add_(0, dst, alpha.unsqueeze(-1) * h[src])
        return self.head(self.lin2(F.relu(out)))

class VAEExpStd(M.VAE):
    def forward(self, x, eps):
        h = self.enc(x)
        mu, logvar = self.mu(h), self.logvar(h)
        return self.dec(mu + eps * torch.exp(0.5 * logvar))

class SwinBlockNoMask(M.SwinBlock):
    def forward(self, x):
        b, hh, ww, c = x.shape
        s = torch.roll(self.norm1(x), (-M.SHIFT, -M.SHIFT), (1, 2))
        s = s.view(b, hh // M.WS, M.WS, ww // M.WS, M.WS, c).permute(0, 1, 3, 2, 4, 5).reshape(-1, M.WS * M.WS, c)
        nw = s.shape[0]
        qkv = self.qkv(s).view(nw, M.WS * M.WS, 3, self.h, c // self.h).permute(2, 0, 3, 1, 4)
        att = (qkv[0] @ qkv[1].transpose(-1, -2)) / math.sqrt(c // self.h)
        att = att + self.rpb[self.rpi].view(M.WS * M.WS, M.WS * M.WS, -1).permute(2, 0, 1).unsqueeze(0)
        att = att.softmax(-1)
        o = (att @ qkv[2]).transpose(1, 2).reshape(nw, M.WS * M.WS, c)
        o = self.proj(o).view(b, hh // M.WS, ww // M.WS, M.WS, M.WS, c).permute(0, 1, 3, 2, 4, 5).reshape(b, hh, ww, c)
        x = x + torch.roll(o, (M.SHIFT, M.SHIFT), (1, 2))
        return x + self.fc2(F.gelu(self.fc1(self.norm2(x))))

class SwinNoMask(M.Swin):
    def __init__(self, w):
        super().__init__(w)
        self.block = SwinBlockNoMask(w)

def timm_swin(img):
    def build(w):
        from timm.models.swin_transformer import SwinTransformer
        return SwinTransformer(img_size=img, patch_size=2, window_size=2, embed_dim=w, depths=(1, 1), num_heads=(2, 4),
                               num_classes=4, drop_path_rate=0.0)
    return build

def imgs(n):
    return lambda _m: (torch.randn(2, 3, n, n),)
nodes = lambda _m: (torch.randn(M.NN_, 5),)
clipx = lambda _m: (torch.randn(4, 6), torch.randint(0, M.V, (4, M.T)))
vecs2 = lambda _m: (torch.randn(2, 8), torch.randn(2, 4))
tok = lambda _m: (torch.randn(0) if False else torch.randint(0, M.V, (2, M.T)),)
tok_tgt = lambda _m: (torch.randint(0, M.V, (2, M.T)), torch.randint(0, M.V, (2, M.T)))
TOKL = {"tokens": "BT"}
# name: (build, example, layouts, run conformance)
C = {
 "5a_convnext_custom": (lambda w: M.ConvNeXt(w), imgs(8), {"x": "BCHW"}, True),
 "5b_convnext_timm": (M.timm_convnext, imgs(32), {"x": "BCHW"}, True),
 "6a_swin_custom": (lambda w: M.Swin(w), imgs(8), {"x": "BCHW"}, True),
 "6a_swin_no_mask": (lambda w: SwinNoMask(w), imgs(8), {"x": "BCHW"}, True),
 "6b_swin_timm16": (timm_swin(16), imgs(16), {"x": "BCHW"}, True),
 "6b_swin_timm8": (timm_swin(8), imgs(8), {"x": "BCHW"}, True),
 "12_clip_logits": (lambda w: CLIPLogits(w), clipx, {"image": "BF", "tokens": "BT"}, True),
 "4a_gcn_index_add": (lambda w: GNNNoAtt(w, "gcn_index_add"), nodes, {"x": "TF"}, True),
 "4b_gcn_scatter_add": (lambda w: GNNNoAtt(w, "gcn_scatter_add"), nodes, {"x": "TF"}, True),
 "4a_BF": (lambda w: GNNNoAtt(w, "gcn_index_add"), nodes, {"x": "BF"}, False),
 "4c_gat": (lambda w: GATRuntime(w), nodes, {"x": "TF"}, True),
 "4c_gat_literal": (lambda w: GATLiteral(w), nodes, {"x": "TF"}, False),
 "13b_vae_exp_decoder": (lambda w: VAEExpStd(w), vecs2, {"x": "BF", "eps": "BF"}, False),
 "1a_mamba_loop": (M.mamba("loop"), tok, TOKL, False), "1b_mamba_cumprod": (M.mamba("cumprod"), tok, TOKL, False),
 "1c_mamba_logcumsum": (M.mamba("logcumsum"), tok, TOKL, False), "2c_rwkv_wkv": (M.lin_attn("rwkv"), tok, TOKL, False),
 "11a_mtp_tied_ls": (lambda w: M.MTP(w), tok_tgt, {"tokens": "BT", "targets": "BT"}, False),
}

def run_conf(build, example, traced, d, r, seeds, grad):
    t = time.time()
    c = validate.module_conformance(build, example, traced, d, r, ADAM, ratios=(1, 2, 4), seeds=seeds,
                                    allow_unobservable=True, gradient_scale=grad)
    return c, time.time() - t

def report(c, seeds, secs, grad):
    need = []
    for axis, checks in c.items():
        failing, under = validate.gate(checks, validate.SMALL_SIZES)
        need += [int(m) for s in under for m in re.findall(r"needs ~(\d+) seeds", s)]
        print(f"conformance[{grad}] {axis}: {len(checks)} checks, seeds {seeds}, failing {len(failing)}, underpowered {len(under)}, unobservable {len(c.unobservable)}, secs {secs:.0f}")
        for f in failing: print("  FAIL", f)
        for f in under: print("  UNDER", f)
        for ch in checks:
            print(f"  {ch.quantity:8s} {ch.name:28s} engine {float(ch.engine):+.2f} meas {ch.measured:+.3f} se {ch.se:.3f}")
    print("unobservable:", [(u.quantity, u.name) for u in c.unobservable], flush=True)
    return need

def main():
    name = sys.argv[1]
    seeds = int(next((a[8:] for a in sys.argv if a.startswith("--seeds=")), 12))
    grad = "init" if "--init" in sys.argv else "training"
    build, example, layouts, conf = C[name]
    print(f"=== {name} layouts {layouts} gradient_scale {grad}", flush=True)
    try:
        traced = trace(build, example, (8, 16), layouts)
    except Exception as e:
        print(f"TRACE FAIL {type(e).__name__}: {e}")
        return
    print(f"trace ok, {len(traced.graph.params)} params; axes {list(traced.build_axes)} bases {traced.bases}")
    ders = {}
    for oname, opt in (("ADAM", ADAM), ("MUON", MUON)):
        try:
            d = derive_for(traced.graph, opt); r = parameterize(d, opt); ders[oname] = (d, r)
            print(f"derive {oname}: {len(r)}/{len(traced.graph.params)} complete={set(r)==set(traced.graph.params)} issues={[str(i) for i in d.issues]}")
            print("stated:", sorted(s.name for s in d.stated))
            print("stated exp/data:", sorted(s.name for s in d.stated if "exp" in s.name.lower() or "data" in s.name.lower()))
            for s in d.stated:
                if "exp" in s.name.lower() or "data" in s.name.lower(): print("  PREMISE", s.name, "::", str(s)[:400])
            print(format_table(r))
            fs = lint(traced, opt, derivation=d)
            print(f"lint {oname}: kinds {sorted(set(f.kind for f in fs))}")
            for f in fs: print(f"  [{f.kind}] {str(f)[:500]}")
        except Exception as e:
            print(f"DERIVE/LINT FAIL {oname} {type(e).__name__}: {e}")
    if not conf or "--noconf" in sys.argv or "ADAM" not in ders: return
    d, r = ders["ADAM"]
    try:
        c, secs = run_conf(build, example, traced, d, r, seeds, grad)
        need = report(c, seeds, secs, grad)
        if need:
            seeds = min(validate.powered_seeds(max(need)), CAP)
            print(f"underpowered (max need {max(need)}); rerun with seeds {seeds}" + (" (CAP)" if seeds == CAP else ""), flush=True)
            c, secs = run_conf(build, example, traced, d, r, seeds, grad)
            report(c, seeds, secs, grad)
    except Exception as e:
        print(f"CONF FAIL {type(e).__name__}: {e}")
main()
