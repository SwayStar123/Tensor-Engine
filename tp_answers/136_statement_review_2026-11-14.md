## Task 136 statement review: PRs #218, #221, #222, #223, #227, #231

**Method.** Everything was read-only: `git fetch`, `git show` and `git diff` against `origin/*`, and `gh pr view`. Statements were compared with the TeX under `references/papers/` and with `docs/papers/`. Lean diffs were grepped for sorry, axiom, native_decide and admit. Refereed reports p67–p75 were read in `results/pro_answers/verify/`. I ran no builds.

**Overall.**
- None of the diffs contains a sorry, axiom, native_decide or admit, and every name the tables cite exists.
- The Lean statements themselves are sound and are honestly qualified.
- The defects are in two places:
  - **The stack is broken.** #227 and #231 fork from an old state and drop reviewed work.
  - **The coverage table is stale** against the refereed P67–P74 reports, and in places contradicts them.

### Cross-cutting must-fix: #227 and #231 are not stacked on #223's tip
- `merge-base(g4, g6)` is `e087acf36`. The G3 and G6 branches do not contain any of:
  - `352843003`, #218's final commit;
  - `30c6a8fb2`, the G1 review;
  - `6f095a477` and `2f5cb8cab`, the G2 review, including `netsor_bplike_inputs`;
  - `2cd5b2a97` and `c00cb0b0c`, the G4 review, including `netsor_asrankstab_witness`.
- Compared with g4, g6 lacks `Initial/BPLike.lean` (351 lines), `Initial/BPLikeDefs.lean` and `ProgramsAS/YangWitness.lean` (183 lines).
- Its `docs/formalization.md` regresses reviewed text:
  - G1 is marked "Done" (line 1002); the reviewed tip says "partly done".
  - G4 is marked "closed" (line 1019) and drops the open VarDim-bridge item.
  - The TP1 NETSOR row (line 985) claims G1 is closed via `netsor_initial_vectors`. The G1 reviewer kept G1 open there until the composed N(μ, Σ) limit was stated, and only `netsor_bplike_inputs` (absent on this branch) states it.
- Both branches re-add the 8 files under `results/pro_prompts/P59–P66` that #218 deleted. `results/` is gitignored and not in the public tree.
- **Verification gap.** #221 and #231 report "whole stack verified at `43fa065f0`", but that commit does not contain the G2 and G4 review tips. No build log in any PR covers `netsor_bplike_inputs` or `netsor_asrankstab_witness`, and the #222 and #223 bodies do not mention either theorem.
- **Fix:** rebase G3 and G6 onto `65246bdac`, remove the `results/` files, and re-verify at the new top.

### #218, the coverage table (`docs/formalization.md` at the #218 tip)

**Must-fix.** Each item contradicts a refereed result.
1. **Line 992, TP3 NETSOR⊤⁺ PL.** The row reads "ψ PL vs polynomially bounded (G5)", with paper errors "—".
   - P70 refutes TP3 `thm:PLNetsorT+MasterTheorem` part (1) [A:73-86]. Its counterexample program has PL φ (1, x, 1+θ), is rank-stable, and uses the bounded test 𝟏{x≠y}.
   - The row should mark the paper statement false and record Lean's PL-ψ form as the corrected theorem, not as a G5 gap.
2. **Lines 985 and 993, and G5 at line 1011.**
   - P70 also refutes TP1 `thm:Netsor+MasterTheorem` [L:2464], `thm:selfParamNetsorplusMasterTheorem` [L:2650] and TP3 `thm:PCNetsorT+MasterTheorem` [A:144-159].
   - G5's "Prove, or give the counterexample" for the parameter-controlled class is settled: refuted.
   - Both rows need 9a entries.
3. **Line 988, TP2 NETSOR⊤⁺.** Paper errors are listed as "typos", but TP2's BP-like ⁺ theorem part 1 [F:270-294] is false.
   - My check: `defn:BPlike` [F:157-165] admits P70's transpose-free program plus one unused zero-mean independent readout. Conditions 1–2 then hold vacuously and condition 3 directly.
   - TP2's conditional rank stability [F:390-394] holds there, as P70 §1.3 notes.
   - So G2⁺ as printed is not provable. Its true target is PL ψ.
   - TP2's own remark at [F:397], that {𝟏, (1+1/n)𝟏} is independent, is wrong too (P70).
4. **Line 986, TP1 VarDim, and G9 at line 1020.**
   - The table lists 9a#11 as "extension unproved". P72's CE 18 (n = ⌊log m⌋, forward-only, product coupling) shows TP1 [L:3811]'s remark that "only min dimension → ∞" is needed is false as an almost-sure statement.
   - G9's target ("a.s. … no ratio limit (TP1)") must be restated as P72's corrected form: a rate uniform over profiles, plus a.s. under Σ N(m)^-s < ∞ or the shared-innovation coupling.
   - Unbalanced transposes fail even in probability (CE 21).

**Should-fix.**
- **G7–G10 statuses.** They are marked "H, open" with prompts P59–P66. The table should say "math closed (refereed), Lean open":
  - G7: P67, P71 Prop 9, P73 §3;
  - G8: P68, P67 §10;
  - G9a: P71;
  - G9b: P72;
  - G10a: P73;
  - G10b: P74.
- **G7's route.** It still names `JointPL → ZdotMom` (M1, M2) as the first missing lemma. The refereed proofs bypass it and give `MomBdd` directly, so the target should be `netsor_moment_mom_bdd_jointPL`.
- **TP4 Setup 7.2(3).** Random initial scalars θ →a.s. θ̊ cannot give convergence under every coupling (P70 §4, P68, P73). The a.s. targets for G1, G8 and G10 must say "on the given space" (P73 E1).

**Verdict: REQUEST CHANGES.**

### #221, G1 (`netsor_initial_vectors`, `netsor_initial_scalars`)

The statements match TP4 Setup 7.2(2), TP1's input G-vars and TP3's 𝒱 in law, at every n. The limit `zV` reads ξ_(<d) only through v = μ + √S ξ.
- PSD S is not a hypothesis. A non-PSD S gives a consistent junk value, and the docs say so.
- The scalar part is a strict special case of TP4 Setup 7.2(3) and is labelled as such: deterministic c n → c₀, the `StableLipAt` route, degree-1 tests only (`programs_as.py:310,315,737`).

**Must-fix:** none.

**Should-fix.**
- The rank hypothesis is `RankStableI` *of the encoding* (`programs_as.py`, claim at line 659). State it natively, or transport Yang's form through the encoding. This becomes moot once G7 is formalised.
- The PR body says G1 is closed for TP1; the tip's table says G1 stays open there. Update the body.

**Verdict: APPROVE.**

### #222, G2 (`netsor_bplike_master_as`, `netsor_bplike_inputs`)

`netsor_bplike_inputs` (tip only, `programs_as.py:829-860`) states TP2 `thm:netsorTMasterTheoremFormal` [F:201-214] at its own generality:
- inputs N(μ, Σ) with PSD Σ;
- readouts with zero mean, independent of the other inputs (condition 3);
- limit (μ, 0) + Bξ with `eqn:extendedMuSigma`'s covariance;
- σ per use with 0 allowed, O(n⁻²) bad events, and a.s. under any coupling.

The only weakening is PL in place of polynomially bounded (G5).

9a#21 is correct. Under the G-var-level reading, v, g¹ = Wᵀv, g² = Wg¹ gives E Z^{g²}Z^v = σ²; I re-derived this through Ż = σ²v. `BPLike` / `BPLikeV` is the semantic reading. It correctly rejects z = v⊙Wᵀv, which TP2's literal condition 1 accepts.

**Must-fix (merge gate, not a statement defect):** no build log at `2f5cb8cab`.

**Should-fix.**
- The body omits `netsor_bplike_inputs`.
- Record that G2⁺ is false as printed (see #218, item 3).

**Verdict: APPROVE on statements.** Merge only after a tip build.

### #223, G4 (`netsor_rank_stability_general`, `netsor_asrankstab_bridge`, `netsor_asrankstab_witness`)
- `YangRankStable` matches TP3 `assm:asRankStab` [A:103-106]: per class, every subset of inputs, rank H = rank of the limit Gram.
- `YangRankStableCond` matches TP1 [L:2457] and TP2 [F:390-394].
- The bridge conclusions are correct: any coupling gives `RankStableG`; the product coupling gives `RankStableI SummableRate` through the second Borel–Cantelli lemma.
- `netsor_rank_stability_general` matches TP3 `thm:rankstabilitymain` [PS:129] for continuous y, yⁱ. It is exact at every n, which is stronger than the paper's form.
- The witness is P70's counterexample program: inputs are multiples of 𝟏 with coefficient 1 + m². That is consistent with P70, because Lean only claims PL tests.

**Must-fix (merge gate):** no build log at `c00cb0b0c` / `65246bdac`.

**Should-fix.**
- Cheaply formalise P70's refutation on this witness: Yang's rank stability already holds, the average of 𝟏{g¹ ≠ g²} is 1, while E 𝟏{Z¹ ≠ Z²} = 0.
- The body still lists the witness as open.

**Verdict: APPROVE on statements.**

### #227, G3 (`netsor_zdot_identification`)

The statement matches TP4 Def 7.3 ZHat/ZDot [TP4:1474-1500] and Rem F.2 [TP4:2456-2466]:
- the Ẑ covariance and cross-class independence;
- Ż in the opposite-class span;
- the adjunction;
- every solution of C a = b gives Ż. Together with clauses (2)–(3) this implies b ∈ range C, so C⁺b qualifies.
- eqn:Zdot for differentiable PL unwindings, with existence of such an unwinding for differentiable φ.

Summing over all earlier opposite-class uses matches Rem F.2 exactly. It is not trivially true.

**Must-fix:** rebase (cross-cutting item).

**Verdict: REQUEST CHANGES,** for the rebase only. The statement is fine.

### #231, G6 (`netsor_general_modes`)

**Must-fix.**
1. **Clause (4)'s a.s. conditional mean uses one fixed B** (`programs_modes.py:58-61`). TP3 [X:24] takes "For each n, … a sub-σ-algebra" B_n of the width-n sampling.
   - The L¹ part covers B_n trivially.
   - The a.s. part does not cover B_n, so the table's claim at line 991 that TP3's conditional-mean clause is covered is too strong.
   - Either prove the B_n form (summable E|X_n − c|^r would do) or record the difference.
2. **Rebase** (cross-cutting item).

**Should-fix.**
- Line 991's status reads "PARTIAL: G5" while 𝒱 is open. Add G6.
- "The PL case of `conj:NetsorTMeanConvergence` [X:79-85]" overstates: the a.s. conditional part holds only for bounded PL ψ.
- The open list omits the NETSOR⊤⁺ and VarDim modes [X:148-149]. The PL versions are reachable now.

**Verdict: REQUEST CHANGES.**

### Main deliverable: gap status

"Table" is the coverage table's status. The reviewed tip is #223, or #227 / #231 for G3 and G6. Where the stale #231 text differs, it is noted.

| Gap | Table status | Assessed status | Left to close it |
|---|---|---|---|
| G1: initial vectors and scalars | #223: partly done; #231: "Done" (stale) | **PARTIAL (Lean)** | An IV-native rank hypothesis, or none once G7 lands. Vectors and scalars together. Random scalars: in probability via P67 Thm 2 / §8; a.s. on the given space via P68 R2 (open, routine); the any-coupling form is impossible. A3(1) parameter-only moments (P67 R2a). External Θ for PL tests (P70 Lemma 1). |
| G2: BP-like NETSOR⊤ | #223: done for NETSOR⊤, G2⁺ open | **CLOSED for NETSOR⊤** (PL; at the #222 tip only, missing from #227/#231) | G2⁺ (⁺ and VarDim), whose printed form is false (P70 plus a dummy readout); the true target is PL ψ. Parity holding only on reachable values. |
| G3: Lean's Z = Yang's Z | square covered | **CLOSED (square)** | VarDim with moments at real ratios (ρ in Ż). |
| G4: rank and zero stability, asRankStab bridge | #223: closed for square; #231: "closed" | **CLOSED (square)** | Bridge to VarDim `RankStableG`. Discontinuous y (G5). Moot for PL tests once G7 lands. |
| G5: classes beyond PL | open (H) | **OPEN, and half refuted** | G5b (parameter-controlled, poly-bounded ψ in ⁺) is false (P70). Corrected PC theorem (P70 (18)) is only a sketch (GAP). G5a (measurable / poly-bounded moment-free): P69 Thm A is credible but unverified (proof in an uncheckable PDF). TP1 controlled: P69 Thm B is a sketch. Controlled with transposes is refuted as an extension. |
| G6: TP3 modes | done for moment-free NETSOR⊤ | **PARTIAL** | 𝒱. The ⁺ and VarDim modes. The per-n B_n a.s. clause. Bounded discontinuous and quadratically bounded ψ (G5a). |
| G7: NoRS, every degree, in probability | open (H) | **Math CLOSED** (P67, P71 Prop 9, P73 §3); **Lean OPEN** | Uniform moment bound ⇒ `MomBdd`; P71's clipping route reuses `VardimPoincare`, then `netsor_moment_master_moments`. Tight initial scalars (P67 §7–8). A3(1). |
| G8: a.s., every degree, no rank hypothesis | open (H) | **Math CLOSED** (P68, P67 §10; no random a.s. scalars); **Lean OPEN** | Gaussian variance inequality, distance-moment lemma, execution-stability lemma (P68 targets). Pathwise route for random a.s. scalars (open, routine). |
| G9: VarDim a.s., feedback | open (H) | **Math CLOSED with corrected statements** (G9a P71, no rank; G9b P72); **Lean OPEN** | Add tp1 9a: [L:3811] a.s. claim false (CE 18). Formalise `vardim_forward_rate`, `vardim_as_of_summable` and P71's feedback moment bound. Math still open: rank-free a.s. feedback at real ratios. |
| G10: NE⊗OR⊤ | open (H) | **Math CLOSED, Gaussian** (P73; P74 rate; complete ⇔ complete initial scalars); **Lean OPEN** | A `Programs.Outer` language and its theorems. The non-Gaussian Lᵖ form (universality) stays open. |

### How far R3 is

In Lean, only G2 (NETSOR⊤), G3 (square) and G4 (square) are closed, and two of those are not yet buildably merged in a consistent stack. Every paper row is still PARTIAL.

The central theorem, TP4 Thm 7.4 (= TP3 NoRS = TP2b), is blocked on formalising G7 and G8, plus random initial scalars (G1). Its mathematics is now fully refereed. The largest remaining Lean items are:
- the moment bound (Poincaré / clipping, or Schatten);
- the G8 concentration lemmas;
- a new OuterNonlin language for G10.

Several paper theorems can never be proved as stated; each needs a "corrected statement proved" row:
- TP1 NETSOR⁺ and self-parametrized;
- TP2 BP-like ⁺ part 1;
- TP3 PL ⁺ part 1 with polynomially bounded ψ;
- TP3 PC ⁺;
- TP1 VarDim's a.s. remark;
- TP2's literal `defn:BPlike`.
