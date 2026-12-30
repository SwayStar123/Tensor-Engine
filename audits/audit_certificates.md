# Audit: derivation certificate route (2026-12-30)

Read-only, nothing run. Trees read: `origin/master` (b7a039b1a9) and `origin/cl-r0c-integrated` (180fbc26a2).
The step-coefficient checker the brief names (`Core/StepCoef.lean`, `AdamCredit`, `useFault`, `adUse`, `coef` / `sx`
lines) is **not on origin/master**; it lives on `cl-r0c-integrated` (also merged into `cl-t10-ct10`), so findings 1 and
3 are against that branch. Finding 2 is on both.

Not covered: `Core/Attained.lean`, `Core/Cert.lean`'s row replay and `Core/CertData.lean` beyond its parser, the Adam
compiler (`AdamCompile*`, `AdamSupport*`), most of `claims/coefficient_certificates.py` past `_forward`. The LP side
(`Verdict.lean`, `Pins.lean`) was read and no weaker-inequality or pin hole was found; axis aliasing (`ray`, `:g`, `$i`
keys) was checked and none found.

## 1. A zero fused parameter-use literal blocks the step coefficients but not the LP exponents — soundness — CONFIRMED-BY-READING

`useFault` (zero / missing `adUse`) enters only `Solved.pointFault`, which only `coefVerdict` reads. The exponent
verdicts (`sigma`, `mu`, `alpha` steps), pins and `ub` bounds of the same solve are computed from `recipe = unmet c rs`
alone, so they certify exactly as with a nonzero literal.

- Cause: `formal/TensorEngine/Core/Chain.lean` `settle`: `own := ... stepVerdict c ds errs recipe ...`, `ubVerdict ...
  recipe`, `checkedPin recipe ...`; only the last field is `recipe.orElse (fun _ => useFault c)`.
  `Proofs/Core/Chain.lean` `step_uses` proves the nonzero literal for `coefVerdict` only; nothing analogous for steps.
  `useLiteral` is read nowhere else on the verdict path (only `AdamCompile`, `AdamCredit`, `Chain.useFault`).
- Reproducer (sandbox, branch `cl-r0c-integrated`), using the repo's own helper in
  `tests/test_derivation_certificate.py`:
  ```python
  from tensor_engine import ADAM, certificate, derive_for
  from tests.test_derivation_certificate import _gated_trainer
  out = {}
  for down in (0.5, 0.0):                      # forward: x + self.w(silu(u(m)) * v(m)) * down
      graph = _gated_trainer(down=down).traced.graph
      _, (e,) = certificate.emit(lambda: derive_for(graph, ADAM), ADAM)
      r, = certificate.check([e])
      out[down] = {str(v): verdict for v, verdict in r.verdicts.items()}
  assert out[0.0] == out[0.5]                  # expected to hold today: the bug
  print({k: v for k, v in out[0.0].items() if "w.weight" in k or "u.weight" in k or "v.weight" in k})
  ```
- Actual: at `down=0.0` the exponents of `w.weight`, `u.weight`, `v.weight` (init and update scale) read `certified`,
  as at 0.5. Supporting evidence without running: `test_fused_use_also_guards_ordinary_step_verdicts_without_a_trainer`
  asserts the `grad` coefficient of `w.weight` at 0 is blocked by `("step reading", False)`. `coefVerdict` reaches
  `fault` only after `d.vars.find? (!settled.contains ·)` passes, so every LP variable in that gradient's support is
  already settled at literal 0. The certificate text differs from the 0.5 one only in `adUse`
  (`test_trained_order_binds_fused_literal_on_the_actual_use` asserts this).
- Expected: with the literal 0 the branch is identically zero. `w`, `u`, `v` get no gradient and their updates move no
  tensor, so the attained-update and non-lazy rows their `mu` is the lex maximum of are not attained
  (`updateAttained_sound` is relative to a rule model with no exact zeros). These exponents must be uncertified, as
  their step coefficients already are.
- Fix: one point gate for the whole solve. Pass `recipe.orElse useFault` (or a `zeroFault` covering every fused
  literal the graph binds) to `stepVerdict`, `ubVerdict` and `checkedPin`, and state `step_uses` for a certified step.
  On origin/master there is no `adUse` at all, so the same graph certifies everything there.
- Related, inside the known-open item (non-parameter zero scale): on the ordinary route `adFactor` is emitted only
  with a trainer (`certificate._trainer_fields`), so an SDPA `scale=0` on the param-less scores contraction is invisible
  to `useFault`. Under Adam, `lrOf` reads no backward row (`stepRule`'s probe), so `lr` and `wd` of `q.weight` /
  `k.weight` are gated only by `mu` being settled and the step claims' credit. The existing test covers `grad` / `eps`
  with a trainer only.

## 2. Coefficient certificates never read `base_factor` — soundness (C ≠ 0 claimed for a zero path) / wrong-coefficient (outside the declared box) — CONFIRMED-BY-READING

`claims/coefficient_certificates.py` builds each coefficient C from `Config.std`, `Config.mult` and `Config.factor`.
`Config.factor` (line ~937) returns `Q(ONE_E, exponent)` with the docstring "base value 1 either way, the executed
default", and `_forward`'s `linear` and `contract` branches use `cfg.init(op)` / `cfg.factor(op)` only.
`op.attrs["base_factor"]` appears in the file once, in a comment (line 1059). The executed model multiplies by it
(`torch_model.py:534-540`: `op.attrs.get("base_factor", 1.0) * value`).

- Where the literal comes from: `frontend.py` fuses `Linear(x) * c` into the producing op (master line 9237, branch
  9268: `producer.attrs["base_factor"] = ... * float(cs[0])`) and SDPA's `scale=` into the scores contraction (master
  6990, branch 7014). Both op kinds (`linear`, `contract`) have readings in `_forward`. An unfused `scale` op is safe:
  it has no reading (`Unavailable`).
- Reproducer (sandbox): trace a module whose forward is `self.r(self.t(x + self.w(silu(self.u(m)) * self.v(m)) * c))`
  (the `_gated_trainer(down=c)` model on the branch; any `nn.Linear(...)(h) * c` with a single use on master), then
  ```python
  from tensor_engine import ADAM, MultiplierFree, derive_for
  from tensor_engine.claims.coefficient_certificates import certify_derivation, format_report
  for c in (1.0, 0.01, 0.0):
      graph = traced_graph(c)
      print(c, format_report(*certify_derivation(lambda: derive_for(graph, ADAM), ADAM, MultiplierFree())))
  ```
  (adapt the call to `certify_derivation`'s return; `tools/coefficient_certificates.py` shows the usage).
- Actual (by reading): the targets, expressions and enclosures for `sigma[w.weight]` / `mu[w.weight]` and everything
  downstream are identical for all three `c`: nothing in the tree depends on the literal.
- Expected: `c = 0.0`: the true limiting coefficient is 0, so "C ≠ 0" must not be certified (uncertified or
  undetermined). `c = 0.01`: the fused literal is equivalent to `std[w] -> c * std[w]` and `eta -> c * eta`, which
  leaves the certificate's declared box (`BOXES["std"] = (1/2, 2)`), so the claimed enclosure and the side conditions
  "certified positive on the box" do not cover the executed model.
- Unverified: whether master's frontend accepts the literal 0.0 (`Builder.factor` fits a power law to the traced
  values). The branch's tests trace `down=0.` and `scale=0.` successfully.
- Fix: read the fused literal as a constant of the tree (`Q(lit(base_factor), exponent)` in `Config.factor` and in the
  `linear` gain); a literal whose interval contains 0 then falls to `build`'s existing "undetermined" path, and a
  nonzero one is carried exactly instead of silently leaving the box.

## 3. `lossDim` is not `seed_attained`'s count — soundness — SUSPECTED

`certificate._loss_law` emits `lossDim = prod(base sizes of every dim of the loss input)` (2 for an undeclared dim), and
`Netsor.provedLoss "cross_entropy" d = 2 ≤ d` takes it as "at least two classes". The docstring says it mirrors
`objectives.seed_attained`, but that function reads the visible key count for a pairwise loss input
(`loss_key_count`: False when the count is 1, when there are no keys, or when a key count grows) and only otherwise
falls back to the dims.

- Consumers: `StepCoef.unprovedSeed` (an `eps` sized at the other gradient scale keeps the init seed) and
  `Netsor.lossLaw` (the master-theorem route).
- Suspected reproducer shape: a cross-entropy loss whose logits are pairwise scores with a key mask leaving one visible
  key per query (so `seed_attained` is False: softmax over one class, gradient exactly 0) while the scores tensor's dims
  multiply to ≥ 2. Expected: "the loss input's law is not proved to keep its seed at init". Predicted actual:
  `provedLoss` true, the `eps` coefficient not blocked on that ground. Not traced to a concrete public-API graph.
- Second shape, shared with the engine's own fallback: logits with dims `(k ≥ 2, classes = 1)`: the product is ≥ 2
  though the class dim is 1.
- Cause: `tensor_engine/certificate.py` `_loss_law` (branch line 140-149); `Core/Netsor.lean:128`.
- Fix: emit the class count `seed_attained` actually reads (the key count or the one class dim), and 0 wherever
  `seed_attained` is false, so the bound field cannot be more permissive than the engine's own decision.

## Counts

soundness 3 (2 confirmed by reading, 1 suspected); wrong-coefficient 0 separate (finding 2's nonzero case);
over-refusal 0; quality 0.
