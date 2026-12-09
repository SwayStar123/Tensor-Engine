# P449a referee (native Opus, 2026-12-09): T1, answer P449a-neon.md

Bottom line: T1 is OPEN with substantial correct progress; not refuted. Core mechanisms right, no fatal error found; "PROVED in full" is an overclaim.
- Forward MatMuls are first uses (remainder 0); every backward vector is linear in backward remainders with forward-exact multipliers, normaliser statistics held as realised moments in Θ.
- Scale-invariance identity at single-use ε = 0 post-activation norms is an exact finite-width fact. Explains depth independence without contradicting G9 T2 (T2's class bound comes from maps nonlinear in a remainder, |R|^{p+1}; MLP/ResNet/gated backprop never creates those).
- Overclaims: theorem bodies are deltas over P445b Lemmas 3–6b asserted "verbatim"; the clamping step has an unresolved "Wait…" repair contradicting Theorem 1's definition of the clamped program; attention, multiple positions, depth tying asserted not proved; several witnesses sketched; Theorem 4 a one-paragraph sketch; the "phase transition" is class-level stated per network.

## Per result
- Identities (1.1)–(1.4), VJP checks, (4.1) attention VJP (n_h factors cancel): ACCEPT.
- Def 1.1 (PL-row): ACCEPT (clamped norm maps row-Lipschitz deg 0, moment-Lipschitz factor (1+|u|); Θ-Lipschitz degrees match d_h = (p+1)d_g).
- Thm 1 Part 1 (localisation): ACCEPT WITH FIXES: δ₀ = min(ε, r/2, 1); allow partial clamping (forward denominators only), needed by Thm 2. Tail on {μ_n ≤ μ*/2} comes at the clamped program's own exponent; every denominator in Thms 2–3 has exponent ≥ β (post-activation s_ℓ 1/(p+1); SubLN 1/d_F; stream/QK norm 1). Backward statistics m̄, ω̃ never in a denominator, enter linearly as moments in Θ (correct TP treatment).
- Thm 1 Part 2 (locally PL-row inherits β*, β_uncond, β_graph): CG; Lemma 6b continuity/compactness for clamped program not written; T4b (LND) branch inherits its "plausible" status.
- Lemma A: ACCEPT (Δ = 1 subcases q = max(2, r/e), q′D_rem ≤ r, 2/q ≥ β; Δ ≥ 2 case).
- Lemma B (sorted pairing): ACCEPT WITH FIX: window J_y = [10⁻², 10] not scale invariant; restate as [a, 10³a]. (rotation inverse, measurability, m − |G| ≤ 9, 2|G|/N₂ ≥ 0.988, Anderson, E min(|17Z|,1) ≈ 0.976, Hoeffding margin checked.)
- Lemma C (VC): ACCEPT WITH FIX: stated for one halfspace; ResNet Gram moments with several ReLU blocks need k-fold intersections (finite VC, state it); rational-approx measurability needs a ≠ 0 or non-degenerate Σ.
- Lemma D (Chernoff tail sum): ACCEPT.
- Thm 2 Part 1 (normalised L-layer MLP upper bound): ACCEPT WITH FIXES (CG). (3.5) holds: Lemma 2 gives b^ℓ = λG_b + c·û, û ∝ h^ℓ ∈ V_ℓ, so ā^ℓ = (γ/r)λP_{V⊥}G_b exactly. Remainder accounting verified (Δu = φ′(ỹ)⊙R; cross term CS degree 2+2d′ ≤ 2(p+1); |Δm̄|, |Δω̃|; layer-1 ω̃ degree 2p+2 exponent 1/(p+1); all-cancelled case Stein deg p+2, Gram 2p+2 → 1/(p+1)). Gradient-norm exponent 1/(2p+1) via Lemma A correct.
  - FIRST FAILING STEP: Step 2's clamping. Thm 1 clamps every moment incl. ω̃, m̄; then P_{V⊥} is a projection only when the clamp is inactive, so (3.5) does not hold identically on Q. The patch ("do NOT clamp ω̃, m̄") changes Q; restate Thm 1 for partial clamping; then (3.5) holds on an event of prob 1 − Ce^{−cν^{1/(p+1)}}, enough since β ≤ 1/(p+1).
  - Re-proof of Lemmas 3–6b with backward statistics in Θ asserted, not written; Kink-case boundary term one sentence.
- Thm 2 Part 2 (witnesses): mostly CG. Case 3 (1/(p_loss+1)) OK with window fix; Case 4 unnormalised/pre-act OK (κ drops ρ_L/ρ_{L−1}, harmless); Case 4 post-act ε > 0 OK for RMSNorm, ω̃ = ‖W_L h‖²/N only when h = x̂ — recompute for LN with bias (works, Ave(x̂) = 0); Case 4 RMSNorm₀ with β ≠ 0 OK; Case 5 (1/(p+1)) correct; Case 2 (2/r_out) only L = 2 computed; "WLOG ℓ* = L−1 by appending linear layers" a sketch.
  - OVERCLAIM, per-network phase transition: RMSNorm₀ with bias β ≠ 0 and odd φ (E â = 0): Onsager remnant at the spike coordinate β(1 − â₁Ave(â)) = O(1), spike effectively cancelled, so "any nonzero RMSNorm bias drops the exponent to 1/(2p+1)" is false per network. Formula stays a valid lower bound.
- Thm 3 Part 1 (single position, untied, Types I/II/III, plain/pre/post-norm ResNets): CG; degree bookkeeping consistent; gated d_U = d_gate + d_F (or d_gate + 1 under cancelled SubLN).
- Thm 3 Part 1, attention / S ≥ 2 positions / depth tying: UNPROVED. First unproved step: backward uses with S^= ≠ ∅ — Lemma 2 adds −Σ_{r∈S^=} α_{t,r}⟨û_s, G_r⟩û_s and a Gram–Schmidt surrogate with realised α, λ; positions can be exactly collinear (x^{0,a} ∝ W₀1), so λ = 0 and A_coeff singular. "Unmixed" never defined.
- Structural (PD): "Var(X^ℓ) ≥ Var(X⁰)" false for post-norm (γ²v/(v+ε)); positivity is what is needed and true.
- Thm 3 Part 2: literal SwiGLU/GeGLU lower bound P(|dev| ≥ 0.15) ≥ c exp(−Cν^{1/3}): ACCEPT. "Exactly 1/3" needs Part 1 upper bound (CG). Types I/II "follow directly" and single-position SubLN 1/2: sketches. "Back to 1/3 under S ≥ 2 attention-mixed SubLN": UNPROVED (no attention witness). Summary-table error: "1/(2p+1) for all L ≥ 1 ResNet gradient norms" — one-block Type I ResNet without W₀ has y¹ = Norm(a₀1) constant, exponent 1.
- Thm 4 (p = 0, arbitrary reuse, T-step SGD): Part 1 (β = 1 for r_out ≤ 2) UNPROVED, plausible (idea |ψ*(u)v| ≤ M₀|v| sound; one paragraph, leans on P445b Lemma 5 without writing gated-product cross terms). Part 2 (one-step SGD) UNPROVED, plausible. Part 3: exponent supremum 2/r_out with log factors; "(LND) removes the polylog" unsupported.
- §6 counterexamples: 1 (RMSNorm₀ Ave(y) = sign(m₁); LN₀ c/σ = (π−1)^{−1/2}) C; 2 (at ρ = 2 sign(χ²_{2n₀} − 2n₀)) C; 3 ((χ²_{N²} − N²)/N → N(0,2)) C; 4 (Ave ∈ {0, ≈0.631}) C; 5 (ε > 0, β ≠ 0) CG; 5 (S = 2 cross-position loss) CG sketch, not attention; 6 (multi-step SGD below 1/(2p+1)) heuristic only; 7 (SwiGLU 1 → 1/3) C.
- §7/§8 "theory now complete for transformer-shaped programs": overclaim.

## Survives
Certified: Thm 1 Part 1 with partial clamping; Lemmas A, B (window fix), C (one halfspace), D; identities (1.1)–(1.4), (4.1); the finite-width identity ā^ℓ = (γ_ℓ/r_ℓ)λ_b P_{V_ℓ⊥}G_b at single-use ε = 0 post-activation LayerNorm (any bias) or zero-bias RMSNorm; CEs 1–4; literal SwiGLU/GeGLU pre-norm lower bound c exp(−Cν^{1/3}).
CG: single-position L-layer MLP on 𝓑_R, scalar gains/biases, true backprop through every normaliser statistic, Smooth-PL(p) (or Kink-PL(0) with positive pre-activation variance) and (PD): P(|dev| ≥ ε) ≤ C exp(−cν^{β_NMLP}), β_NMLP as (3.2); witnesses at class level. Same for single-position untied attention-free plain/pre/post-norm ResNets, Type I/II/III, β_Res (4.3), upper bound only.
Unproved: attention, S ≥ 2, depth tying, Thm 4, per-network phase transition.

## Must-fix for a retry
1. Restate Thm 1 for partial clamping; prove (3.5) on the clamp-inactive event; delete "Wait" text.
2. Write the delta proofs of P445b Lemmas 3, 4, 5, 6b under PL-row with backward statistics in Θ (Θ-Lipschitz degrees, moment fixed-point continuity on K′ × B_K, Kink boundary term).
3. Lemma B window [a, 10³a]; Lemma C to finite intersections of halfspaces.
4. Thm 3: write the S^= ≠ ∅ backward step (extra Lemma 2 terms, collinear positions, singular A_coeff); define "unmixed"; give attention-mixed SubLN and depth-tied witnesses or drop.
5. Write Type I/II ResNet witnesses (spike source row = readout matrix; that block's activation keeps J_y).
6. Phase transition as a class statement; add the odd-φ RMSNorm-bias cancelled case.
7. Fix summary row "all L ≥ 1 ResNet gradient norms", post-norm (PD) wording, κ's ρ factor.
8. Thm 4: full proof for at least one reuse pattern (two-step SGD on a 2-layer tanh MLP) or label conjecture; drop "(LND) removes the polylog".
9. §6.6 heuristic → computed witness or labelled heuristic.
