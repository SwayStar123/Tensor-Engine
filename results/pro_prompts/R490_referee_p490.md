# R490: referee of P490 (answer 00dddd0962)

Verdict: the real-valued soundness proof is correct and the p₂ bound is correct. The delta-rule tables are correct; with odd β and no erase the derivation is strictly better than the shipped rule. One must-fix gap: the recommended solver loses gated models. A finiteness contract was stated as a theorem but is false for IEEE.

## A (must fix): `wild` at Z collapses gated delta rules to mixed
A gate that isn't total (β = sigmoid(·), decay = exp(·), anything through act/div) has fin = false. On the first pass, at p = Z, `mul(decay, Z)` and with erase `mul(write, Z)` are wild, so N(Z) = M and the inflationary iteration gives P = M. Example for the key of k, (Q,K,V,B,D) = (E,O,E,E,E): N = [Z→M, O→O, E→M, M→M]. The iteration gives M; shipped and the truth give O.

Fix: soundness needs only a post-fixpoint above Z (`state_invariant_of_post`), so choose by candidates:
```lean
def choosePar (N : Par → Par) : Par :=
  let p₁ := N .zero
  if N .zero ⊑ .zero then .zero
  else if N p₁ ⊑ p₁ then p₁
  else if N .odd ⊑ .odd then .odd
  else if N .even ⊑ .even then .even
  else .mixed
theorem choosePar_post (N : Par → Par) : N (choosePar N) ⊑ choosePar N
theorem choosePar_least (hm : ParMonotone N) (hq : N q ⊑ q) : choosePar N ⊑ q
```
It is never less precise than p₂ and takes at most 5 passes.

## 1. Finite-on-finite contract (qualification 3)
- Over ℝ it isn't needed: the real theorem never reads fin/wild.
- For floats, `total_kernel_finite` as a theorem is false. IEEE add/mul/ein/sum/sq overflow. Counterexample: S_t = 2S_{t−1} + x_t, then out = mul(z, S) with a zero z, claimed Z, gives NaN.
- div(0, e) with an even e whose value is 0 is a pre-existing hole of the same kind.
- Make the contract a hypothesis `NoOverflow` of the float execution predicate, never a lemma. `finiteRec_sound` then follows by induction on t.

## 2. p₂ bound: correct
The lattice has height 2, so p₃ = p₂ always. Keys and own-values blurring change only N. For m simultaneous slots, 2m+1 holds.

## 3. Soundness induction: correct
It uses only zero ⊑ P, N(P) ⊑ P, holds_mono and per-step body soundness at the fixed P, so the non-monotone inv/wild are harmless. Body facts hold for t < T and state facts for t ≤ T. WF must require that next's cone (stopping at loops) reaches exactly one `.state`.

## 4. Output law U(P): correct
An odd state does not make the output odd: sq(state) is even.

## 5. delta_rule: tables correct, all rows recomputed
N(p) = A·p ⊔ J, with J = B·K·V and A = D (no erase) or D·(E ⊔ B·K²) (erase); L = Q·N(P). Where derived and shipped (QKV·any[B,D]) differ:
- no erase, B = O, D ∈ {E, Z}: derived QKV·O, shipped M (derived better, sound);
- B = O, D = Z with erase: derived O·QKV, shipped M;
- B = Z: derived Z, shipped QKV.
Erase with an odd B and a signed D is M in both. Odd β needs a raw linear β, since a sigmoid β is never odd.

## Premises the engine must state
1. Parities are proved for the real-valued execution. They hold for the float run only if (a) no value overflows or becomes NaN/±∞ at any node or recurrence step, (b) rounding is sign-symmetric and both runs use the same reduction order, and (c) every executed divisor is nonzero.
2. The state starts at exactly zero.
3. A key's flip relates each input as a whole tensor; own-values keys are covered only through blur/own_mixed.

## Lean to formalise
- Definitions: Par.Le, scan with .state/.loop, solveStates, choosePar, finStep/chooseFin := F true, ExecutesRec (σ₀ = 0, σ_{t+1} = X_t(next), alias as a move, loop = stackAt).
- Theorems: holds_mono, holds_stackAt, choosePar_post, choosePar_least, state_invariant_of_post, body_prefix_sound, factsRec_sound (hypotheses WF, input Holds, ExecutesRec), outputRec_sound.
- Float, separately: finiteRec_sound under NoOverflow.
