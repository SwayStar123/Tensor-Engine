import sys, math
sys.path.insert(0, "/home/user/pr283")
import torch
from tensor_engine import ADAM, derive_for, parameterize
from tensor_engine.primitives import delta_rule, of as OF
from tensor_engine.torch_model import GraphModel, Shape
import tests.test_delta_rule_gate_laws as M
from tests.test_recurrence import _mean_band
from tests.test_delta_mixers_gate import mixer
torch.set_num_threads(1)
laws = delta_rule.gate_laws
def run(label, make, base, scale, T, ratio, erase=True, seeds=32, inscale="c"):
    M.BASE, M.SCALE, M.T, M.RATIO, M.SEEDS = base, scale, T, ratio, seeds
    g = make()
    d = derive_for(g, ADAM); rules = parameterize(d, ADAM)
    model = GraphModel(g, d, rules, Shape(base, {"width": ratio}, {}))
    ins = {inscale: scale ** 2} if inscale else None
    derived = model.predicted_rms(T, inputs=ins)["o"][0] ** 2
    delta_rule.gate_laws = lambda op: dict.fromkeys(laws(op))
    pooled = model.predicted_rms(T, inputs=ins)["o"][0] ** 2
    delta_rule.gate_laws = laws
    out = []
    for seed in range(seeds):
        torch.manual_seed(seed)
        m = GraphModel(g, d, rules, Shape(base, {"width": ratio}, {}))
        inputs = {t.name: torch.randn(M.BATCH, T, m.ctx.numel(t.dims)).reshape(M.BATCH, T, *(m.ctx.numel((dim,)) for dim in t.dims)) * (scale if t.name == inscale else 1.0)
                  for t in g.tensors.values() if t.producer is None}
        with torch.no_grad():
            _, rec = m(None, record=True, inputs=inputs)
        out.append(rec["o"][0].double().pow(2).mean().item())
    mean, band = _mean_band(out, 2)
    st = sorted(s.name for s in OF(g.tensors["o"].producer).stated(g.tensors["o"].producer))
    print(f"{label:40} measured {mean:.5g} band {band/mean*100:.2f}%  derived {(derived/mean-1)*100:+.2f}%  pooled {(pooled/mean-1)*100:+.2f}%  stated={[s for s in st if 'gate' in s or 'norm stat' in s or 'scan' in s or 'coupling' in s]}", flush=True)
B = dict(M.BASE)
run("kda rank2 scale4 r8 T16", lambda: M.graph("kda"), {**B, "rank": 2}, 4.0, 16, 8.0)
run("kda rank8 scale2 r4 T32", lambda: M.graph("kda"), {**B, "rank": 8}, 2.0, 32, 4.0)
run("bottleneck rank4 scale8 r16 T16 noerase", lambda: M.graph("bottleneck", erase=False), B, 8.0, 16, 16.0)
run("bottleneck rank2 scale4 r8 T64", lambda: M.graph("bottleneck"), {**B, "rank": 2}, 4.0, 64, 8.0)
from tests.test_delta_mixers_gate import BASE as KB
run("mixer(True) [eps_onset_check KDA] r8 T16", lambda: mixer(True), KB, 1.0, 16, 8.0, inscale="x")
run("mixer(True) x*4 r8 T16", lambda: mixer(True), KB, 4.0, 16, 8.0, inscale="x")
