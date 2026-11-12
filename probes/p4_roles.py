"""Item 4: roles.parameter_roles of Llama and DeepSeek; DeepSeek params (and fraction of the release-P DeepSeek's
parameter count) whose role key equals some Llama role key.
Traces: the release traces OOM on this 15 GB box (see out/p1_release_OOM.txt), so role keys come from smaller traces of the
same classes (Llama vocab 256 seq 128 width 256/512 L1/2; DeepSeek = coord._config's small design: Dims small, vocab 320,
seq 128, width 128/256, depth 1/2, experts 4/8). Parameter counts are the RELEASE P proxies' (Llama d512 L8; DeepSeek d512
L2 E8, release Dims, vocab 50304), built on the meta device."""
import argparse
import collections
import torch
from common import *
from experiments.release import coord
from tensor_engine.roles import parameter_roles

# Llama
lb = lambda width, depth: Llama(width, depth, 256, 128, 64, True)
lt, ld, lr_, _ = derive_rules(lb, 256, 128, {"width": [256, 512], "depth": [1, 2]})
llama_roles = parameter_roles(lt.graph)
# DeepSeek, coord's small design
widths = list(coord.WIDTHS["deepseek"])
cfg = coord._config(argparse.Namespace(log2_lr=-8, steps=coord.STEPS, arch="deepseek", device="cpu"), "deepseek", "engine", widths[0], 1, widths)
arms._cached_engine.cache_clear()
dt, dd, dr_, = arms._engine(cfg)
ds_roles = parameter_roles(dt.graph)

for tag, roles in (("llama", llama_roles), ("deepseek", ds_roles)):
    print(f"\n== {tag}: {len(roles)} graph params")
    for n, r in roles.items():
        print("  ", n, r.role_key, "gates", r.gates)
llama_keys = {r.role_key for r in llama_roles.values()}
matched = [n for n, r in ds_roles.items() if r.role_key in llama_keys]
print(f"\nDeepSeek graph params: {len(ds_roles)}; with a role key equal to some Llama role key: {len(matched)}")
print("matched:", matched)
print("unmatched:", [n for n in ds_roles if n not in matched])

# release-P DeepSeek parameter counts (meta device), mapped to engine names with the small trace's name map
rcfg = release_cfg("deepseek")
with torch.device("meta"):
    model = arms.construct(rcfg, sparse_moe=False)
counts = collections.Counter()
for n, p in model.named_parameters():
    counts[dt.engine_name(n)] += p.numel()
total = sum(p.numel() for p in model.parameters())
m = sum(counts[n] for n in matched)
print(f"\nrelease P DeepSeek total params {total}; unmapped to graph: {sorted(set(counts) - set(ds_roles))}")
print(f"matched params' count {m}: fraction {m/total:.4f}")
print("count per engine name:", dict(counts))
