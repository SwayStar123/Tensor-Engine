"""Per-block gradients of the hyper-connection parameters after k executed Adam steps (the check's groups, lr, eps,
betas, inputs and held selections: `validate._module_measure`'s step loop continued), per depth and seed."""
import json, sys, time, re
from common import *
from tensor_engine import ADAM
from tensor_engine.torch_optim import DEFAULT_BETAS, EngineOptimizer

depths = [int(x) for x in sys.argv[1].split(",")]
seeds = range(int(sys.argv[2]), int(sys.argv[3]))
out, base_lr = sys.argv[4], float(sys.argv[5])
record = {0, 1, 2, 4, 8, 16}
r, base, fixed, roles_at = setup()
traced = r.traced
pat = re.compile(r"^(enc|dec)\.(\d+)\.(attn|moe)\.hc\.(alpha_pre|base_pre)$")
with open(out, "a") as f:
    for L in depths:
        for seed in seeds:
            t = time.time()
            with V.HeldSelection() as held:
                model, inputs, scale = model_at(r, base, fixed, seed, depth=L)
                st = gradient_pass(r, roles_at, model, inputs, held)
                batch, T = st.rows(roles_at)
                opt = EngineOptimizer(traced.param_groups(model, r.rules, scale, base_lr, V.BASE_EPS / T,
                                                          optimizer=ADAM, base_betas=DEFAULT_BETAS))
                for step in range(max(record) + 1):
                    if step:
                        opt.zero_grad()
                        held.rewind()
                        traced.hold_modes(model.train())
                        st = V._ModuleRecorder(model, inputs, traced.stack_outside, frozenset())
                        st.run(*inputs)
                        loss = st.loss(roles_at)
                        loss.backward()
                    if step in record:
                        row = {"depth": L, "seed": seed, "step": step, "g": {}, "alpha": {}}
                        for name, p in model.named_parameters():
                            m = pat.match(name)
                            if m:
                                row["g"].setdefault(f"{m[1]}.{m[3]}.{m[4]}", {})[int(m[2])] = p.grad.pow(2).mean().item()
                                if m[4] == "alpha_pre":
                                    row["alpha"].setdefault(f"{m[1]}.{m[3]}", {})[int(m[2])] = p.item()
                        f.write(json.dumps(row) + "\n")
                        f.flush()
                    opt.step()
            print(L, seed, round(time.time() - t, 1), flush=True)
