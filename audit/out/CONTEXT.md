# Shared context for the gpt-certificate audit (read fully)

Repo /home/user/Tensor-Engine, branch audit-gpt-cert = master @ df7e407 (c1d5109 + one Lean-only commit). Read CLAUDE.md: it binds.
You are an independent auditor: the goal is to show the headline result is WRONG, not to confirm it.
Headline: `PYTHONPATH=. /home/user/venv/bin/python -m tools.cert_whatif --strict --models gpt` prints
"coefficients 57, certified strictly 57" (reproduced here, 36 s). It was 0/57 one commit earlier (9767377).

Environment (already set up, do not reinstall): python = /home/user/venv/bin/python (torch cpu), always PYTHONPATH=.
The verified core is built: tensor_engine/_core/libtecore.so (tensor_engine.core.available() is True).
Do NOT rebuild the core, do NOT edit engine code (tensor_engine/, formal/, tools/, tests/). Read-only w.r.t. engine.
Put your scripts in /home/user/Tensor-Engine/audit/<yourname>_*.py ; outputs in /tmp/claude-0/s/828641313035/scratchpad/.
Do not git commit / push; the lead does that.

HEAVY JOBS: the machine has 4 cores / 15 GB, shared with 3 other auditors. Run every command that takes > ~5 s
of CPU (derivations, emit, certificate.check, conformance, torch runs) under the shared lock:
  flock /tmp/claude-0/s/828641313035/scratchpad/heavy.lock <cmd>
Never kill processes you didn't start. Never end your turn while your own background job runs; wait in a foreground loop.

What is known so far:
- gpt = tensor_engine.model_zoo.models.gpt() (2 layers, LayerNorm as gain norm + bias, nanoGPT-like; width grows
  heads at fixed head_dim, d_model, d_ff). Cert = one solve, axis width, optimizer ADAM. 57 coefficients:
  sigma/mu of every weight, mu of biases, alpha[scores0/1]; values: embeddings/norm gains/biases 0, hidden
  sigma -1/2 mu -1, head sigma -1 mu -1, alpha[scores] 0 (head_dim is fixed).
- Emission: `tools/cert_whatif.py: emit(model)` -> list[certificate.Emitted] (text, variables, bound_digest, solution);
  `certificate.check(emitted, accept=frozenset())` -> Report (verdicts per variable, reads (claims, premises), ...).
  Raw core call: `tensor_engine.core.ask("cert\n" + text)` returns the raw report (format parsed in
  tensor_engine/certificate.py:_report). A cached emission of gpt is pickled at
  /tmp/claude-0/s/828641313035/scratchpad/gpt_emitted.pkl (list[Emitted]).
- Certificate text lines: `var i KIND owner`, `op j <fields: passes, addends, zero, odd, carry, sums, ...>` (graph,
  emitted by Python: certificate.graph_lines/node_fields), `row b form`, `pin`, `point x*...`, `step t duals`,
  `disj`, `proof`, `ub`, `call`, `why`, `stated premise [op]`, `decided premise how`, `axis`, `assume`, `xf`, `order`.
- What changed at c1d5109: formal/TensorEngine/Core/Divisor.lean `exactScale` / `scaleOf`: a forward-scale DIVISOR
  (negative read of an F variable, e.g. a norm dividing by its input's rms) is read as attained, dropping the per-op
  premise "attained divisors" (rest key "divisor"), whenever `Cert.exacts` (Core/Cert.lean `exactOf`) decides that
  op's exact scale and the op's forward terms (read without the divisor premise) peak at it at x*. gpt does NOT
  state "attained divisors"; that is why it was 0/57 before. Proof: Proofs/Core/Divisor.lean `exactScale_attained`
  is only an unfolding lemma (exactScale's output equals what it computed); its docstring says attainment of the
  exact forms "is Cert.exactOf's trust (its trusted passes field and average law), not proved here".
- exactOf trusts Python-emitted graph fields: `passes` (op output equals an input at init: adds an exactly-zero param;
  core only checks the param has no sigma var), `coreAverage` (an average's Gram law, Core/Overlap.lean), and
  `uncorrelatedSum` (`addends` field && Core/Slices.lean `uncorrelated`, built from Python `odd`/`carry` facts).
  Single-term ops (terms.length == 1, !addends) need no uncorrelatedness at all. exactInput defaults an unknown
  tensor (graph inputs) to exact scale 0 (Exp.one).
- Premises used by all 57 (each by all 57): contraction forward product law, contraction forward moments,
  coefficient-gradient independence, vanishing Z-dot, activation gradient independence, value independence,
  values-gradient independence, bounded radial share, floored divisor eps-free branch at ln1_0/ln2_0/ln1_1/ln2_1/ln_f,
  gradient independence, unbuilt change independence, change terms not anticorrelated, spread attention beyond the
  sample, symmetric activation input, random forward independence, conditionally Gaussian update coherence,
  random backward independence, product change moments; 24 also use propagation split's draw law.
