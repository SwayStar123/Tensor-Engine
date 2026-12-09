# Derivation certificates

A derivation's exponents are certified by a checker in the verified core: Python emits a certificate per final LP
solve, `Core/Cert.lean` (compiled into the native library, `cert` request) checks it and reports each solved exponent
`certified` or `uncertified: <first rejected row and reason>`. Without the core every exponent is
`uncertified (core unavailable)`. Emitter: `tensor_engine/certificate.py`; report: `tools/derivation_certificate.py`.

## Format (one line each)

- `graph <sha256>`: `certificate.graph_digest` of the derived graph (ops, tensors, dims, parameters, attributes), the
  graph `frontend.trace` checked equal to the module; the report echoes it and `check` refuses a mismatch.
- `axis`, `var i <kind>`; the LP as `solver_certificates.certify` writes it: `row b form`, `pin`, `point`, `step t
  dual` (exact rational duals).
- `call <direction> <fields>`: every rule call made while the LP was built (`solve.row_log`), in the rulecheck
  protocol's fields (`Rules/Fields.lean`), the LP unknowns as `$i` keys beside the axis.
- `why` per row: `rule var calls` (a term of those calls minus the bounded variable), `require calls`, `bound var`
  (recipe Θ(1)), `desideratum name`, `premise name`, `none reason`.
- `stated`, `rests claim premise` (from `Stated.consequence`), `decided premise how` (`Derivation.decided`),
  `desideratum`.

## Checker statement

A row is justified when its `why` checks: the named calls, replayed by the Lean rule model on the branches the call
takes (`Linear.specialize`) under the linearity guard (`Core/Linear.lean`: no comparison reads an unknown), yield a
term in the bounded variable's channel equal to the row; every premise of every claim those branches read is stated.
Unjustified rows are masked to `0 ≤ 0`. Coefficient `k` is certified iff `Lp.check` accepts the masked LP restricted
to step `k` and the steps its duals read. Proved (`Proofs/Core/Cert.lean`): `verdict_none_lexMax` (a certified
coefficient is lexicographically maximal over the masked LP), `masked_row`, `errors_none` (each kept row is the
certificate's row with a checked justification). Open: the replay lemma, that a guarded replay's term equals the rule
model's term at every point of the ray (`specialize` and `linear` commute with `eval`); until then a row's meaning
rests on the rule model's differential tests.

## Fact classes

| class | checked by |
|---|---|
| rule term / require | Lean replay of `Rules/Model.lean` (the rulecheck-verified model), channel match |
| recipe bound | the row is `x_var ≤ 0` |
| desideratum | named, unrelaxed (relaxed and union pieces are `none`) |
| premise | listed `stated`; a claim's `rests` premises must be stated |
| decided (draw independence, read analysis, …) | not checked: the reason names the Python decider (future core fact checkers) |

Outside: the frontend trace and torch (the graph hash ties to the trace's graph-equals-model check, which stays
Python plus its differential tests); `parameterize` (lr / ε / multipliers from exponents) is not yet certified.
Credit does not yet follow certification (`claims/credit.py` untouched in this phase).

## Prototype: dense Llama proxy, Adam, width

`python tools/derivation_certificate.py llama-dense`: one LP solve (axis width, 505 variables, 78 solved exponents).

- **Coverage: 5/78 exponents certified** (μ of `tok`, `wq`, `wk`, `wv`; σ of `blocks.0.attn_norm`); 826/1186 rows
  justified. Exponents equal a plain derive's (emission changes nothing).
- **First blockers** (per uncertified exponent): 37 a fact decided in Python (random forward independence,
  `measurable.independent_where_read`), 33 a frozen read, 2 a union piece, 1 a symbolic branch (norm delta's
  `saturate`). Lifting one class by a what-if premise: decided → 5, frozen → 31, union → 7; all three → 34, the rest
  then blocked by claim-level premises (`linear_init_forward` rests on unbuilt change independence; `mul_delta` on
  aligned routed product) and the one symbolic branch.
- **Costs**: trace 14.8 s, derive 11.7 s (13.5 s with emission), certificate 2.69 MB (3925 lines), checker 0.25 s.

Zoo (certified/total per solve): mlp 3/9; lookup_mlp 3/6; prenorm_mlp_stack 2/9, 2/9, 2/5; transformer 4/40; gpt 3/57;
deep_transformer 13/28, 15/29, 8/15; attention_block 5/16, 2/17, 3/8.

Plants (`tests/test_derivation_certificate.py`): clean accepts (certified exponents equal the derivation's); a
corrupted row coefficient, another op's rule instance, a wrong optimum and a premise used but not stated each reject
with their reason; no core → `uncertified (core unavailable)`.

## Blockers and next steps

1. Premise attachment is per claim (`Stated.consequence`), the engine's per op reading: generate per-reading
   premises into the rule data, so a reading resting on an unstated premise is a real rejection.
2. Decided facts: core fact checkers for draw independence / read analysis (`measurable.independent_where_read`).
3. Frozen reads (previous solve's exact scale) and union pieces: certify across solves (chain the reports) and write
   the union's uniqueness argument into the certificate.
4. Python-only rule parts: symbolic `Saturate` branches, `factor_unknown`, copy deviations / fixed sums.

## Extension: DeepSeek-V4.1 and K3

Same emitter, more rule coverage (MoE routing, MLA, hybrid attention rules are already in the rule model where
rulecheck covers them). Phase 1's blind spots this removes: per-coefficient attribution (a coefficient's certificate
is exactly the rows its duals read, `closure`), and the function-level trace (each row is replayed from its call, not
credited by the function that produced it). Each coefficient of those models is then reported certified or names its
first rejected row.
