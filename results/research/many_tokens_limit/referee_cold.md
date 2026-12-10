# COLD referee of RESULT.md (many tokens per step)

Nothing run. Read RESULT.md alone first; then LA/LB, PA, PB, REF, DP, assumptions.py, finite_width.py, findings_log
2026-11-23/24, PROTOCOL.md. Verdict: the conclusions are mostly supportable, but the headline "step <= 1 PROVED" and the
theorem's class T are broader than what the files prove, one cross-reference dangles, and §5.5 contradicts PROTOCOL.

## MUST-FIX

1. **"Step <= 1 PROVED" is over-scoped (§0.2, §3 header, §3 Theorem, §6).** PB Thm 1 is proved "at initialisation" for
   a layer whose coordinates are iid given the layer below; PB's own header says "trained steps SKETCH" and "later
   steps: [IH], gap G2". REF Part 1 (Thm 1 row): "for deeper layers 'coordinates iid' is [IH]/gap G2". So the claim holds
   for first-layer / lookup-type reads (h = W0 x, rows independent), not for a hidden layer of a depth-L net after the
   first update. Also in class T: "coordinate sums with Lipschitz summands" rests on PB Thm 4, which REF marks SKETCH
   beyond row-separable Phi (concentration UNVERIFIABLE); "top-r spectral data" rests on PA T3, whose Weyl step REF says
   "is not valid as written". Replace the Theorem heading and status with:
   > "Theorem (PROVED at step 1 for reads of a layer whose coordinates are iid given its inputs (first layer, lookup
   > reads, and per-token backward at step 0: PB Thm 1, 2, 3; PA T2). SKETCH: coordinate sums beyond row-separable
   > summands (PB Thm 4), top-r spectral data (PA T3, needs value >= c‖K0‖‖G0‖ for the Weyl step). CONDITIONAL on [IH]:
   > hidden layers after any update and all steps >= 2.)"
   and change §0.2 to "(step 1 PROVED for iid-coordinate reads; hidden layers and steps >= 2 CONDITIONAL on [IH])".
2. **Error term is mis-stated.** The theorem divides only the B_noise term by c_pop. PB Thm 1 gives |R_i| <= t·mean|g|
   with t ~ (log Q/n)^½, an absolute error; REF (Thm 1 row): it "yields an exponent only if Lambda_pop >> sqrt(log Q/n)".
   Relative error needs the same division. Replace the displayed formula by
   > read_{n,Q} = read_pop · (1 + O( [(log Q/n)^½ · m̄ + r_∞/n·|read_pop| ] / c_pop ) + O(√(B_noise/Q)/c_pop)),
   or, simpler, state "(1 + O(ε_n,Q / c_pop)) with ε_n,Q = (log Q/n)^½ + r_∞/n + √(B_noise/Q)" and add "requires
   c_pop >> (log Q/n)^½". Also the B_noise term has no stated proof: PB Thm 1(b) gives O_P(Q^-½ sd_ν(g_i K)), a
   read-specific sd/Λ ratio, not the Frobenius B_noise = tr Σ_g/‖S‖_F² of PA. ADV: "B_noise(n) is n-free: I derived it,
   did not verify it" (adversary.md:186). RESULT §2(b) calls all these "n-free ratios" as if proved. Add: "B_noise n-free:
   ASSUMED (ADV did not verify)", and name the ratio as sd_ν(gK)/Λ_pop.
3. **Dangling reference.** §3 Class-T exclusions end "except as [H-mix] below"; no [H-mix] exists in RESULT. Delete the
   phrase, or define it. Replace the bullet with: "reads with token mixing downstream of the read matrix (attention over
   T = 1024 >= n): not covered (PB G6)".
4. **§5.5 contradicts PROTOCOL.md (lines ~196-215).** RESULT: deriving P_eff(∞) "turns 'undetermined' into a derived
   crossover". PROTOCOL: "P_eff and the meeting fan do not determine the width drift of the loss-optimal lr: an
   engine-rendered toy on its plateau drifts -0.27 / -0.17 octaves per doubling ... undetermined, not tested". Also
   findings_log 2026-11-23: theory kernels "read 1.1-1.7x too high ... so they are not wired as a per-read source", and
   2026-12-01: no derived P_eff for depth-read pseudo-queries. Replace §5.5 with:
   > "5. Finite width. A derived P_eff(∞) would locate each sign read's step-one crossover (π P_eff(∞)/2 − 1); it does
   > not by itself derive the loss-optimal lr drift (PROTOCOL: a toy on its plateau drifts -0.27/-0.17 octaves per
   > doubling), and today's theory kernels read 1.1-1.7x high on deeper blocks (findings 2026-11-23). Open (todo O-item),
   > validation only against the measured 700-3,900."
6. **"P_eff(Q) has saturated" is not shown (§0.3, §2c, §3).** The data are 107/68/51/42 at 1/16/64/256 sequences; the
   findings say "P_eff falls with B toward the shared-mean limit, not a power of B", i.e. still falling 18% over the last
   4x. And saturation is shown for lookup reads only; the 700-3,900 deeper-matrix values are one batch size. If they
   still grew with Q they would be the c_pop = 0 behaviour, not P_eff(∞). Replace "P_eff(Q) saturates at P_eff(∞) =
   1/Corr² < ∞" by "P_eff(Q) falls toward P_eff(∞) = 1/Corr² for lookup reads (107/68/51/42); for deeper reads the
   limit is not measured", and drop "has saturated" from §2c; keep the conclusion (fixed Q vs fixed Q/n) only as
   "sees P_eff within ~20% at Q >= 64 sequences".
7. **§5.4 PRODUCT_SCALE_COEFFICIENT clause: name collision and over-reach.** In assumptions.py:712-730 "Q" is the number
   of causal-product *queries* (d* >= 4Q−2; "in training that Q counts the stated run length"), not tokens per step. A
   clause saying the budget need not count tokens will be read as changing that Q. PB Thm 2 is a per-token, step-0, W0
   used-once, token-separable-downstream norm band; it does not give "every coordinate and slice alike" (the premise's
   delocalisation) and not the summed vector (REF: "does not bound summed backward products"). Replace the clause with
   > "At step 0, where W0 is used once and no op downstream of it mixes tokens, each token's W0^T g stays within [1−ε,
   > 1+ρ+ε] of its CLT size for every token of any batch (many_tokens_limit PB Thm 2); tokens per step do not count as
   > queries there. Per token only: the summed vector and trained steps stay under the premises below."
   and say in §0.5 that two premises are touched, not one.
8. **Q-dependent CLT is not an engine outcome (§5.3 ii).** The check sends structural zeros of c_pop to "CLT with
   Q-dependent size". CE-1 shows the size and exponent depend on the path Q(n); with "No Q axis" (§5.1) the engine cannot
   state such a coefficient. It must report the read as **undetermined (Q-path-dependent)**, never as fan_in/2. Replace
   "These read CLT with Q-dependent size, never ALIGNED" by "These are undetermined along Q ≳ fan_in (the exponent depends
   on the path), never ALIGNED and not INDEPENDENT either".

## SHOULD-FIX

9. **§5.2 wording is not minimal.** It deletes "rank one, built from past inputs", the definition of `Structure.ALIGNED`
   (engine_map: "ALIGNED gain fan_in ..., no token count"), and adds a tokens-per-step threshold ("past tokens ≈ fan_in
   they do not") that holds only for the c_pop = O(1/n) case. Smaller correct text, keeping the original and its tail:
   > "... its action sums over fan-in like a law of large numbers (gain fan_in, claims.ALIGNED_UPDATE_ACTION). This needs
   > the update's population pairing with the tested input (its average over the data law, which the batch average
   > approaches as tokens per step grow) to be nonzero with a width-free law; the batch's own inputs stand in for it
   > only while tokens per step are below ~fan_in. It fails if the tested input is unrelated to the update's input side
   > (then fan_in/2, CLT at fixed tokens per step; undetermined along growing tokens per step), and the maximal-update
   > coefficients read from it overstate the update's effect."
10. **§5.3 decided check is under-specified for the verified core.** Say what graph facts decide each part. (i) token-axis
   taint: graph structure, fine. (iii) mixing downstream: structural, fine. (ii) "unseen row", "zero broadcast mean" are
   data facts, not graph facts, and "tied or symmetric init" needs an equivalence-of-rows decider; give, per item, the
   input (graph / declared data law / init) and the polarity of the verdict (sound = never says "nonzero" wrongly), or
   cut (ii) to the part the graph decides (identical-row / tied init). Also say which Core module and that the planted
   fault for each decision is distinct.
11. **§0.1 "Q is the wrong variable" is stronger than CE-1 allows.** For the embedding table with flat V ≫ n, c_pop = O(1/n)
   and Q is the right variable (REF §ii: "real for LMs in two places"); the release escapes only through Zipf V_eff = 79
   ≪ n, and REF §iii.7 adds "rare tokens are CLT-class at every release width" (Λ ~ f_u). Neither reaches §0. Add to §0.1:
   "inside F2 (n-free kernels, mass-weighted tested input); for V_eff ≳ n token laws and rare tokens, Q is the variable
   (CE-1)." Also §0.2 "Exponents survive" should read "asymptotically in n; the window can be pre-asymptotic (§0.3)".
12. **Adam outside the theorem, not flagged where it matters.** §3 "Not covered" lists EMA clocks and k growing, but §0.2
   and the §2a Adam column state the exponent claim without that scope; the release has k = 512. Add "(sign at step 1;
   EMA clocks and k growing not covered)" to §0.2.
13. **Literature table.** 
   - Zhang 2410.21676: the bearing "B_noise n-free, expected not proved" overstates. The theorem is existence of a w "by
     definition of limit" for each fixed B (critical_batch.md:156), and the quote is a hedged expectation about the
     *critical batch size*, not B_noise. Rewrite the bearing: "CBS width-invariance expected beyond some width; no rate,
     not B_noise."
   - TP4b row: the quoted sentence is the repo's own note (`tp4b.md`:26, "Axes. ..."), not the paper's TeX. Mark it
     "(note)", or quote tp4b.tex :200/:661. Same for "Depth ... fixed constants".
   - TP4 row: the same paper sentence says growing training time with width is "straightforward" (tp4.md A10). Add to the
     bearing "t(n) straightforward, not done".
   - Koltchinskii–Lounici fragment is not in lit_A (which has "≍ ||Σ||(sqrt(r(Σ)/n) v r(Σ)/n)"); it comes from
     prover_A.md:63. Source it so, or use LA's text. The Paquette row has no quote ("LA entries 7a/7b") although the brief
     required exact quotes; give one or mark "no quote".
   - Spot-checked OK against lit_A/lit_B or docs/papers: TP2 item 8, TP4 "training time independent of width", DMFT
     :495, Bordelon–Pehlevan O(P/N), Atanasov, Vyas, BAP 2402.01092, Mei et al. both fragments, Nguyen–Pham, Sakai–
     Imaizumi, Lingle (both quotes), Complete(d)P, Ba et al., Dandi, Arnaboldi. No row looked attributed from memory.
     The ≤125-char web fragments are labelled as such; fine.
14. **Sources line lists COLD (`referee_cold.md`)** as a source REF-style input; RESULT cannot have used it. Delete "COLD"
   until its items are folded in.
15. **Bloat.** 228 lines (under the 300 cap) but 3,330 words in 120-char lines with 5 dense tables. The P_eff(∞)/n crossover
   is restated in §0.3, §2b, §2c, §3, §4 (last paragraph) and §5.5; the Adam walk and k/n four times; §6 repeats §3
   Status. Cut §2(b) and §2(c)'s "problems that do exist" bullets to one sentence each pointing at §0.3, drop the §4
   closing paragraph, and shorten §6 "What stays open" to a pointer to §3 Status. Target ~170 lines.

## OK

- **CE-1, CE1, CE-2, CE-4 and the Gram/band rows**: re-derived by REF; numbers consistent (0.4375, MP edges, 1/Q²+...).
- **PB Thm 5 correction** (Corr(μ_i·, h(x)), not P(μ=0)=0) and the P_eff(∞) = 1/Corr² formula, 41.6 vs 35.1, are carried
  into RESULT faithfully (REF §iii.5). "at least linearly in Q" for c_pop = 0 matches REF §iii.6.
- **Consistency with CE-4 and the P_eff crossover**: "exponents survive" does not contradict them, because CE-4 is the
  c_pop = O(1/n) negation of [H-c] and the crossover is a constant at fixed n-free P_eff(∞); only the headline wording
  needs the asymptotic qualifier (items 11, 12).
- **§2c protocol verdict** (hold Q fixed; Q/n never crosses 1 at 128-1024; T/n at d1024, k/n at d512, D/P at n ≈ 949)
  matches DP and PROTOCOL's 412,000 hard-count figure and the Q-ladder ≈ $90 arm.
- **No new axis / theory-only**: P_eff, B_noise/Q and read_rank already carry Q's channels; measured P_eff appears only as
  validation. §5.1 is consistent with "fully general, no special cases": the new check keys on token-axis taint and
  structural zeros, not on architecture or role names (the "router ties" example in §6 is an instance, not a rule).
- **PRODUCT_SCALE_COEFFICIENT/TRAINED_RANDOM_BACKWARD_INDEPENDENCE unchanged for ρ >= 1 trained lower bound**: correct
  (P60c, REF MF9); the tall band Q-free: correct (Davidson–Szarek, init matrix only, as RESULT says).
- **§6 unblocks**: (C5′) is labelled for class-T reads with [H-T],[H-c], k fixed (right once item 1 scopes "step <= 1");
  the E1 replacement is correctly marked CONJECTURE; compute-not-prove "proved at step <= 1, conditional beyond" needs
  the item-1 scope; router-ε as a structural zero at init is stated "open" for trained values (right). Spec v3 section
  C resolution is fine given item 8.
- **Brief coverage**: literature table, verdicts 2(a)-(c), theorem with hypotheses and an exact obstruction, seven
  counterexamples, engine action (axis decision, premise wording, decided check, demo protocol), unblocks for trained
  CLT / compute-not-prove / spec v3: all present. Missing only: the Weyl non-degeneracy condition for top-r reads (item
  1) and a stated confidence on "B_noise n-free" (item 2).
