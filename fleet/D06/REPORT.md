F200-D06 | NEGATIVE | no unsound coefficient on sharing / reparametrisation; 4 non-soundness findings (1 crash, 3 refusal-quality)

# F200-D06: dynamic soundness hunt, parameter sharing and reparametrisation

Master bbf02df, verified core built (`tools/build_core.py`), Adam unless noted, width axis `widths=(4, 8)`.
Repro: `python harness.py models [--two] [--noconf] [label ...]`, `python setup_checks.py` (from `fleet/D06`).
Logs: `logs/`. The conformance row is `validate.module_conformance(seeds=2)` gated at `SMALL_SIZES`.

**Limit of the evidence.** No conformance row failed, but at 2 seeds 85-95% of each row's checks are unresolved
(underpowered), so the rows only show no gross miss. The soundness argument for the tied answers is the
symmetry check below, done by hand, not a measurement. Depth, batch and SGD conformance were not run.

## Per model

| model | verdict | answer vs untied / explicit spelling | conformance (checks / failing / unresolved) |
|---|---|---|---|
| tied emb = head (`head.weight = emb.weight`) | answered | emb `n^-1`, lr `n^-1`, eps 1; fc std `n^(1/2)`, lr 1, eps `n^-2`. Untied: emb 1 / fc `n^(-1/2)` / head `n^-1`. Tied = untied muP under emb -> emb/n, fc -> n fc (Adam lr, eps follow). `F.linear(h, emb.weight)` spelling: identical | 30 / 0 / 27 (untied 39 / 0 / 36) |
| same, SGD | answered | emb lr `n^-1`, fc lr `n^2`: the same rescaling of untied (n, 1, `n^-1`) with lr -> c^2 lr | not run |
| tied emb read through `* sqrt(width)` | answered | emb `n^-1`, fc std 1, lr `n^(-1/2)`, eps `n^(-3/2)` | 30 / 0 / 25 |
| logits = E^T E[ids] (no layer between) | answered | emb std `n^(-1/2)`, lr `n^(-1/2)` (untied: 1 and `n^-1`) | 15 / 0 / 12 |
| W and W^T, hidden n x n | answered | same as untied (`n^(-1/2)`, lr `n^-1`) | 49 / 0 / 44 |
| W and W^T, tied autoencoder (n x 8) | answered | w std `n^(-1/2)`, lr `n^(-1/2)` (untied: 1 / `n^-1`): hidden preactivation is `n^(-1/2)`, output Theta(1) by the Gram LLN | not run (my model had an unread `inp`; conformance refused it, correctly) |
| one module at two depths (`fc(tanh(fc(h)))`) | answered | same as two modules; `F.linear` spelling identical | 49 / 0 / 45 |
| one block applied 3 times (fixed) | answered | hidden rule | 61 / 0 / 57 |
| one block applied `depth` times, depth axis | refused | loop: "the builds trace to different graphs"; `ModuleList([blk] * depth)`: "stack 'blocks': the forward does not execute added block '1'" | - |
| `parametrizations.weight_norm / orthogonal / spectral_norm`, custom `register_parametrization` | refused | "torch parametrizations of ['weight'] are not traced" (`frontend.py:1724`) | - |
| legacy `nn.utils.weight_norm / spectral_norm` | **crash** | `KeyError: 'fc.weight'` (finding 1) | - |
| hand weight norm `g * v / v.norm()` | refused | "arithmetic between parameters ['fc.weight', 'g'] is not modelled" | - |
| hand `(W + W^T) / 2` | refused | "parameter map on 'fc.weight' is unsupported for linear" | - |
| LoRA, frozen base, fixed r, B = 0 | answered | A std `n^-1`, lr `n^-1`; B lr 1, eps `n^(-3/2)`; base lr None. Unfrozen base: same A, B | 50 / 0 / 45 |
| LoRA, r = n/2, scale alpha / r | answered | A std `n^(-1/2)`, lr `n^-1`; B lr 1, eps `n^-2` | 50 / 0 / 44 |
| LoRA merged `W + s B @ A` | refused | "arithmetic between parameters ['A.weight', 'B.weight'] is not modelled" | - |
| `requires_grad=False` on inp / fc / out | answered | lr, eps None on the frozen one; others unchanged | fc: 35 / 0 / 32 |
| `weight.detach()` in the forward | answered | read as frozen (lr None), same as the flag | not run |
| `torch.no_grad()` around the layer | refused | "graph check parameter gradient differs for 'inp.weight' (max abs difference inf)" | - |
| half the rows detached (`cat`) | refused | "operation cat on parameter 'fc.weight' is not an elementwise map" | - |
| gradient zeroed / row-masked by a tensor hook | answered at trace, refused at setup and conformance | finding 2 | refused |

Setup (`Traced.init_`) on a target whose sharing or trainability differs from the trace (tied vs untied both ways,
frozen vs trainable both ways, grad-hooked): all 5 refused, naming the reading.

## Findings (4; none changes a coefficient)

1. **Legacy weight / spectral norm crash instead of a refusal.**
   `torch.nn.utils.weight_norm(self.fc)` then `trace(...)` -> got `KeyError: 'fc.weight'`, expected a `FrontendError`
   like the parametrize one. `frontend.py:7269` (`parameter_orientation`, from `linear_module` at 6619 reading
   `mod.weight`): the module's `weight` is a plain tensor recomputed by a forward pre-hook, so it is in no parameter
   table. Fix: where a module rule reads a parameter attribute, refuse any attribute that is not a registered
   parameter of the module (one check in `param_linear` / the parameter-read path), not a legacy-API special case.
2. **A parameter with tensor hooks is answered by `trace` and refused only later.** `fc.weight.register_hook(...)`:
   `trace` + `derive_for` return a table with fc trainable; `init_` / `module_conformance` refuse ("tensor hooks run
   code the trace does not see", `frontend.py:2918`). A user who only exports the table (`export_rules`) never sees
   the refusal, and the table calls a never-stepped weight trained. Fix: run the same hook check on the traced builds.
3. **`torch.no_grad()` refusal names the wrong thing.** Got "graph check parameter gradient differs for 'inp.weight'
   (max abs difference inf)"; expected the cause (a detached region). It is refused only because the graph check
   happens to catch it. Fix: read the grad mode of each op at trace time and refuse (or model as detach).
4. **Without the core an lr differs, not only eps.** LoRA with r = n/2: B lr `n^-1`, eps `n^-2`, A eps `n^-2` without
   the core; B lr 1, A eps `n^-1` with it (`logs/derive_nocore.log` vs `logs/conformance_core.log`). README says
   "coefficients can differ (eps sizing on unproven reads, for one)"; conformance without the core is refused, so
   the fallback table is unmeasured. Not shown wrong; worth stating that lr can move, or checking the fallback is
   conservative for lr.

## Not covered

Depth / batch axes, SGD and Muon conformance, weight decay and betas, tied weights inside a traced stack (the
frontend has refusals for sharing between repeated blocks, untested here), LoRA `pretrained=`, attention.
