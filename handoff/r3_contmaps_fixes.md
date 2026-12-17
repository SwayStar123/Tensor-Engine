# Fixes for cl-136-r3-contmaps (from one statement review + one code review)

Worktree /home/user/wt-thm3, branch cl-136-r3-contmaps (head e6ee0fc163). Lean area formal/TensorEngine/Proofs/DyckTracking/.
Claims in tensor_engine/claims/dyck_tracking.py (regenerate with `python -m tensor_engine.claims --write`).

## MUST
1. Witness (SqrtWitness.lean, claim `dyck_cont_map_witness`) is degenerate: the map's input is the constant-zero moment,
   so √|·| is only ever evaluated at 0 and θ̂ = θ*. Redesign: scalar 0 a moment with a nonconstant test (e.g. eg(u₀), or
   eg(u₀)^2 as in rmsUsage), so the empirical map input fluctuates around its population centre c; map
   Φ x = √|x₀ − c| (non-Lipschitz exactly at the centre). If tractable, add a term discontinuous away from the centre
   (e.g. + indicator{x₀ − c > 1}) so `MapsCont` is NOT discharged by global continuity, and let a gate read the map's
   output (e.g. u₀·rmsScale(θ₁) style, Dich via positivity) so the map feeds the dynamics. Keep `¬ PolyMaps`.
   Fix descriptions: SqrtWitness.lean:1 and :96, claim text ("RMS-style program") must say exactly what the program is.
   Delete `sqrt_feedback_rate` (a bare instantiation; the claim covers the hypotheses) and the extra `#print axioms`
   lines added in DyckTracking.lean (the generated Axioms file prints them). Finish the truncated `used_by` (claims ~395).
2. Claim `dyck_population` text: drop the stale "polynomial growth and polynomially bounded difference quotients" opening
   (claims ~97) and say the uniform-over-all-profiles sentence (~112-116) holds under `PolyMaps`.
3. Claim `dyck_feedback_witness` (claims ~373-388, FeedbackWitness.lean:267): the theorems it says are non-vacuous now
   need `PolyMaps U` / `MapsCont U K R`; add `PolyMaps rmsUsage` and `∀ R, MapsCont rmsUsage 2 R` (via
   `PolyMaps.mapsCont`) to the witness statement and identity. That gives `PolyMaps.mapsCont` a use.
4. Dead code: delete `PolyLip.locBdd` (ThetaJet.lean:418) unless you give it a real use; delete `stepCap_of_poly`
   (ChkRate.lean:279, no caller).
5. Duplication: `fb_rate_cont` (FbCont.lean:33-47, 81-126) repeats `fb_rate_core` (FbCore.lean:200-214, 250-312).
   Factor one lemma: given the fit data and chains, an index and a schedule with ν^(-3/8) ≤ τ, τ ≤ r i,
   τ·stepPoly ≤ 1 and the error threshold X > (|Mf|+1) ρ^cf τ, the bad event has probability ≤ Ks/ν^s. Both theorems
   then only choose τ.
6. No `;`-chained lines: MapCont.lean:81, 83, 91, 128; SqrtWitness.lean:29 (and any others you add).

## SHOULD (do these)
7. Strengthen `MapsCont` to `∀ x ∈ mapCentres U K R ℓ, ContinuousAt Φ x` (continuity at each point of the compact
   closure plus the global `LocBdd` gives a uniform modulus by a Lebesgue-number argument); remove the IsOpen/V
   plumbing in `exists_map_modulus`. Update claim text and docs. If this turns out not to be provable cheaply, keep the
   open-neighbourhood form and say in the claim text that it follows P484.
8. `fb_rate_cont` hypotheses `hr₀`, `hrr` (FbCont.lean:23-24) follow from `hs₀` (size ≥ 1 ⇒ r i ≥ 1/max s₀ 1): derive
   them, simplify Theorem.lean:49-51.
9. Long lines: wrap at 120 (Regression.lean:35 docstring; Population.lean:143, 197; FitPackage.lean:208, 275;
   Good.lean:70; Skip.lean:48; Uniform.lean:92; FbCore.lean:216; claims:212, 291).
10. Docs: docs/formalization.md:1241-1245 parenthetical → "maps locally bounded and continuous at their centres
    (`MapsCont`, via `fb_rate_cont`)"; move "maps done: …" out of docs/todo.md:241 into a short docs/done.md entry
    (append-only file: append at the end).
11. Add to docs/todo.md (O-item for Theorem 3, next to the local-jets line) one line: "Refactor: replace the
    `PolyMaps U ∨ ρ bounded` disjunction by one `Ctl ρ ‖x‖ ⇒ Ctl ρ |Φ x|` premise and pass populations down from the
    top caller (drops `hg` from five declarations and `Fitted.maps`)." Do not do that refactor now.
