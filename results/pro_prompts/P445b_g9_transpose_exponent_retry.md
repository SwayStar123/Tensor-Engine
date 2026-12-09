# P445b: G9 sharp transpose exponent, refereed retry (final clean proof)

You are a research mathematician. Work in plain mathematics; no Lean. You may read the repository in your working
directory with read-only commands; never modify a file. Read these three files first, in full:

1. `results/pro_prompts/P445_g9_transpose_exponent.md`: the problem, the refereed givens (G1), (L), (F), (W1), (W2), (S).
2. `results/pro_answers/P445-neon.md`: your previous answer. Lines 1–31 are a truncated first draft and are void; the
   body (from "# Solution to P445") is the answer that was refereed.
3. `results/pro_answers/P445-referee.md`: the referee's report on it.

## Referee's verdict (quoted as givens; do not re-derive what is marked C)

The main theorem is accepted as correct with fixable gaps (CG): for p ∈ ℕ₀, every D ≥ 1, transposes, arbitrary matrix
reuse, multiple classes, PL moment feedback, on balanced boxes, P(|dev(n)| ≥ ε) ≤ C exp(−c ν^{β*}) with
β* = min(1, (p+1)^{−⌊D/2⌋}, 2/((p_out+1)(p+1)^{⌊(D−1)/2⌋})), with matching witnesses A/B/C (correct), and T3 (iff) follows.
Correct as written (C): Lemma 1, Cor 1a/1b, identity (2.1) of Lemma 2, the spike degrees (2.2), Lemma 3, witnesses A/B/C,
the case split, T3, β_fwd redundancy.

Objections you must fix (each is a must-fix):
1. **Lemma 2, Step 1 (independence)** is terse ("rotating bases"). Write it out: the σ-algebra 𝒢_{t−1} of all observed
   A_m h and A_mᵀ h up to step t−1 and ξ_{<t}; the conditional law of P_V^⊥ A P_U^⊥ given 𝒢_{t−1} (state and prove, or cite
   exactly, Bayati–Montanari 2011 Lemma 11 in the form used); why the G_t are i.i.d. N(0, σ²I) rows independent of each
   other and of the past, with adaptively chosen (data-dependent) inputs and both orientations of a reused matrix.
2. **Lemma 6, Ż identification.** You assert that the Gaussian-projection form Ż = σ²(ρ_in/ρ_m) 𝓘_t(Π_{𝓗_t} Φ^h) is
   "precisely Yang's" Ż. Prove it: via Stein's identity show it equals Yang's Σ_y Z^y E[∂Z^x/∂Ẑ^{Wy}] (for PL, possibly
   non-differentiable φ, through the mollified identity of Lemma 3), and match the VarDim ratio factor to the limit
   definition used by the repo (read `tensor_engine/claims/vardim.py` and the Lean `VardimZdot` / `class_zdot_identification`
   statements on branch `origin/claude/stoic-mccarthy-g877iz` with `git show`, and say which normalisation you match).
3. **Lemma 4(2) envelope degree** is stated with d_g(D); a test or terminal moment may read g^s with d_g(s) > d_g(D).
   Use max_{s ∈ in(ψ)} d_g(s) (or the uniform (p+1)^{⌊(D−1)/2⌋}) and recheck every downstream use.
4. **Lemma 5** contains a mid-proof "Wait:" repair (line ~233) and sums over s < t that should range over in(t−1).
   Rewrite it cleanly. Restrict to p ∈ ℕ₀ (the project's PL degrees are natural numbers), and say so.
5. **T4b(3) is false as stated** (referee's counterexample: g¹ = A₀1, h¹ = φ(g¹), g² = A h¹, h² = 1, g³ = Aᵀ1, ψ reads
   (g², g³): the graph gives d_g(3) = p+1 but g³ is exactly i.i.d. N(0,1)). The degree must count only r ∈ S_t^⊥ whose g^r
   is a data-ancestor of h^{t−1}. T4a, T4b(1), T4b(2) were unproved sketches.

## Targets, in priority order

1. **A single clean, final write-up of Theorem T2 (both directions), Corollary T1 and Theorem T3**, incorporating fixes
   1–4, lemma by lemma, with every hypothesis explicit and no "wait" repairs. Keep the parts marked C verbatim or
   shortened; spend the effort on fixes 1–4. This is the document a formalizer will follow.
2. **T4 done right.** Define the corrected per-program invariant (data-ancestor refocusing degree, readout costs, moments)
   and prove (a) the per-program lower bound β(𝒫) ≥ β_graph(𝒫) unconditionally (no non-degeneracy) if you can, else under
   an explicit, checkable non-degeneracy hypothesis; (b) a matching per-program witness statement: for which programs is
   β_graph attained for some choice of the PL maps of the given degrees? State exactly what is proved.
3. **Go further**: the most valuable consequence you see (for example the MLP forward+backward corollary, or a statement
   an engine could compute from a traced graph), proved, not sketched.

## What to deliver

- One document, one draft. Clear theorem statements; lemma-by-lemma proofs; explicit or traceable constants; named
  inequalities in exact form. Mark any uncertain step; an honest "open, here is why" beats a false proof.
