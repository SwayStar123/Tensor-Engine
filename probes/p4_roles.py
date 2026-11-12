"""Item 4: roles.parameter_roles of Llama P and DeepSeek P traces (release P proxies); how many DeepSeek parameters and
what fraction of DeepSeek's parameter count have a role key equal to some Llama role key."""
import collections
from experiments.release import arms
from tensor_engine.roles import parameter_roles
from common import release_cfg, timed

out = {}
for arch in ("llama", "deepseek"):
    cfg = release_cfg(arch)
    arms._cached_engine.cache_clear()
    with timed() as t:
        traced, derivation, rules = arms._engine(cfg)
    roles = parameter_roles(traced.graph)
    model = arms.construct(cfg, sparse_moe=False)
    out[arch] = (traced, roles, model)
    print(f"{arch}: engine trace+derive {t.seconds:.1f}s; graph params {len(roles)}")
    for n, r in roles.items():
        print("  ", n, r.role_key, "gates", r.gates)
lt, lr, lm = out["llama"]
dt, dr, dm = out["deepseek"]
llama_keys = {r.role_key for r in lr.values()}
# parameter counts per engine name: sum torch params mapping to that engine name (stacked blocks repeat)
def counts(traced, model):
    c = collections.Counter()
    for n, p in model.named_parameters():
        c[traced.engine_name(n)] += p.numel()
    return c
dc = counts(dt, dm)
total = sum(p.numel() for p in dm.parameters())
matched = [n for n, r in dr.items() if r.role_key in llama_keys]
print(f"\nDeepSeek graph params: {len(dr)}; role key equal to some Llama role key: {len(matched)}")
print("matched:", matched)
print("unmatched:", [n for n in dr if n not in matched])
m = sum(dc[n] for n in matched)
print(f"DeepSeek parameter count (torch model, release P proxy, d512 L2 E8): {total}; matched params' count {m}: fraction {m/total:.4f}")
print("per engine-name counts:", {n: dc[n] for n in dr})
