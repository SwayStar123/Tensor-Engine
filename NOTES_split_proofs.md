# Batch: proofs of the forward split's soundness (task 107 goal 2)

Repo: Tensor Engine (read CLAUDE.md first; its rules bind). You are in a git worktree on D:. Do NOT commit (the sandbox
cannot create git's index.lock); leave the changes in the working tree.

## Context
`formal/TensorEngine/Rules/Split.lean` models `tensor_engine/solve.py`'s `_forward` (read it, lines ~5400-5470): an
init-coherent use's input split into its own component (coherent reading at each own scale, input 0 substituted) and
the remainder (incoherent reading, `incoherentCtx`), and a stream update's writes' part identical in every block
(one-vector reading `oneVectorCtx` at each choice of the identical part's scales). `splitForward` runs every reading's
`forward` and concatenates the terms. `Rules/Sweep.lean`'s `nodeRun` now calls it.

## Goal: replace every `sorry` (4) with a proof; do not change any statement
1. `Proofs/RuleCheck/SplitBasic.lean`: `splitForward_nil`, `splitForward_sound`. Pattern: `BridgeGraph.lean`'s
   `forwardNode_localSound` and the lemmas it uses (`fwdHypPrim_sound`, `forward_of_noGrown`, the `grown` case). Note the
   later readings run from the effects state the earlier ones left (not `{}`): you may need a lemma that `forward`'s run
   from a state `s` is the run from `{}` with the effects appended (or prove the per-reading bound from any start
   state); the requirements of every reading are in `eff.requires`.
2. `Proofs/RuleCheck/SplitClaims.lean`: `splitHyp_linear_own_of_claim` and `splitHyp_residual_means_of_claim`.
   - Linear: readings are [coherent at `o` (subst [(0,o)], ctx), remainder (no subst, `incoherentCtx op ctx`)]. Use
     `FwdHyp.prim` with `FwdHypPrim.linearCoherent` (own quantity c² sd²) and `FwdHypPrim.linearInit` (input = the
     full mean square; `initCoherent op (incoherentCtx op ctx).assumptions = false` by the filter). The real second
     moment comes EXACTLY from `linear_init_coherent_identity_holds` (Proofs/Linear.lean): k²(c²(n m4 + n(n-1) sd⁴) +
     sd² Σ E z²). The remainder's Σ E z²/n is ≤ the input's mean square (z mean zero, independent of the row:
     E (c W + z)² = c² sd² + E z²). Sizes: `SizeTheta` (see `Link.lean`'s `forward_linear_coherent_of_claim`, the
     model to copy: ratio bounds, `sizeRatio`); FwdHypPrim's `n` is the real N^fan_in.
   - Residual: readings are [CLT (no subst, ctx) via `FwdHypPrim.residual`, one-vector (subst [(1,c)],
     `oneVectorCtx op ctx`) via `FwdHypPrim.residualTied`]. `OpsReal/Elementwise.lean`'s `residualStack_eq` gives
     x0 + Σ (m + ξ_l) k; (a + b)² ≤ 2a² + 2b² and `sum_of_mean_plus_noise_identity_holds` (Proofs/Sums.lean) give
     E z² ≤ 2 E x0² + 2 k² (L² m² + L s²). `residualTied` needs `sumGains d "aligned" one = pure gs`: prove it exists
     for every d (it should: unfold `sumGains`, `effectiveCount`); do NOT add it as a hypothesis unless it is false,
     and then say why.
3. Add nondegenerate witnesses at the end of SplitClaims.lean (statement quality bar, docs/cloud_tasks.md): one
   corollary per theorem instantiating it on a concrete family that is not a one-point space, not zero noise, and
   where the split matters, e.g. linear: Ω N a product of two uniform sign spaces (row entries ±sd, sd² = 1/n,
   z_j = ±1 independent of the row), n = ⌈N⌉ (fan_in exponent 1), c N = N^(-1/2) (own fraction → 0); residual:
   ξ_l independent signs ±s, mean N^(-1/2) ≠ 0, L = ⌈N⌉. Conclude `SplitHyp` at concrete exponents (`Exp` values
   for a single axis; see how `Concrete*.lean` build them). If constructing the probability space is very costly,
   do the residual one first and report what blocks the other.

## Rules
- Never change a statement (definitions in Rules/ and the theorem statements included). If one is false or
  unprovable as stated, stop on it, explain why with a counterexample in your final message, and continue with the rest.
- No `sorry`, no new `axiom`, no `native_decide`, never derive `False` from a `sorry`. `#print axioms` of each theorem
  must show only propext, Classical.choice, Quot.sound.
- Lean, thin builds only: `export ELAN_HOME='D:\Lean\elan' PATH="/d/Lean/locked:/d/Lean/elan/bin:$PATH"
  LEAN_NUM_THREADS=6`, then in `formal/`: `/d/Lean/locked/lake env lean TensorEngine/Proofs/RuleCheck/SplitBasic.lean`
  (imports are built) or `/d/Lean/locked/lake build TensorEngine.Proofs.RuleCheck.SplitClaims`. Never a full build,
  never `/d/Lean/elan/bin/lake` directly. Prefix every lake command with
  `"C:/Users/ASUS/AppData/Local/Python/pythoncore-3.15-64/python.exe" "C:/Users/ASUS/ccpool/ccpool.py" heavy --`.
- Lean code lean and readable: short docstrings, no restating signatures, helper lemmas only where reused or needed.
- Final message: per theorem, proved or not (and why), the `#print axioms` lines, any helper lemmas added.
