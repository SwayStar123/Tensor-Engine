PART=first-step  model=deepseek_v41
commit run: 70ab28fd052e08dda8ba35dd8f45a5271f28179d
result: FAILED, no pkl (results/release_status/ never created)
exit code: 1 (tensor_engine.errors.DerivationError, not OOM)
peak RSS: peak=2090296 kB (last sample before failure; no /usr/bin/time, apt install of 'time' failed)
wall time: 321s (the earlier two attempts died at startup: /usr/bin/time missing, then ModuleNotFoundError 'tests'; fixed with PYTHONPATH=repo root; wrapper unchanged)
nproc: 4
               total        used        free      shared  buff/cache   available
Mem:              15           0          13           0           1          15
Swap:              0           0           0

Error: tests/test_release_checks.py:179 _mean_squares -> param_groups(model, 1.0, DEFAULT_EPS, optimizer=ADAM, ...) -> torch_bridge.py:81 require_branch -> parameterization.py:199 raises DerivationError:
embed.weight at ratios {'width': 4}: multiplier, init_std, lr, eps, weight_decay undetermined past crossover at width: eps-dominated branch of enc.0.attn.body.kv_norm.weight / enc.0.attn.body.c_norm.weight / kv_global_norm.weight / dec.0.attn.body.kv_norm.weight (limit attenuation exponent -1/2, a diagnostic).

Memory: not the cause. RSS ~1.0 GB during trace, ~1.4-1.5 GB through derivation and first-step measurement, 2.09 GB at the last sample inside attend.py; peak stayed under ~2.1 GB. Growth was under frontend.trace/solve.build, then step flat; jump of +0.57 GB at 09:18:25 under primitives/attend.attend via torch_model.execute.
