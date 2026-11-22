# Referee report: `nar/theory/THEORY.md` (per-coefficient narrowing, targets 1-3)

Independent referee. Nothing in the repository was edited; no pytest, no Lean. Work in `nar/ref/`:
- reruns of `run_mlp.py`, `controls_mlp.py`, `corners_mlp.py`, `toys.py` (copies; outputs `*.rerun.out`): **identical**
  to the shipped `.out` files apart from timings;
- `fuzz_L.py` (`fuzz1.out`, `fuzz2.out`): random search for a counterexample to Thm 2.11;
- `p153toy.py`: P153's attainment toy run through `L`;
- a comparison of the stored `u0_l*` duals with the script's nominal re-solve (all nine equal).
Engine facts marked "code reading" below are my reading of `tensor_engine/solve.py` at this checkout, not executed.

## Verdict

The LP mathematics (§2.1-2.6, both hardness reductions) is correct; I re-derived every proof and found no error
in a displayed proof, and could not break Thm 2.11 (the main new algorithm). The definition (§1.2) is the right one
and the document is clear that family adequacy is an extra premise that must be charged. The must-fix items are all
at the seams: where dataflow narrowing is combined with family narrowing, where the phase rule meets the code, two
false or ill-defined "PROVED" lines in the test order and in §3, and the conformance rule. None of them overturns
a theorem's proof; four of them change what may be shipped.

## MUST-FIX

**M1. Dataflow narrowing and family narrowing are combined by intersecting two supports (§1.6 with §2.10 / §3).**
The document's own Prop 1.4 c says an intersection of supports need not be a support. Thm 1.8 gives the support
`Q_c(w⁰)`: the slots read **on the nominal run**. Prop 2.14 (and the box tests) give a support `R ∪ (𝒢∖𝒢_LP)`: the
other premises held nominal. The reported set drops both the unread names and the family names, which is the
intersection. It can fail: in a world where an LP name `X` takes an alternative content, `P1` can take another branch
and read a slot `Z ∉ Q_1(w⁰)`; a world differing on both `X` and `Z` is covered by neither certificate. The same hole
is in Thm 1.2: `𝒢` and "every content correct" are defined from the nominal run, but `D(w*)` may read slots that the
nominal run never read.
*Repair (missing lemma, proof is two lines).* Let `W'` be the enumerated worlds (alternatives on `𝒢_LP`, nominal
elsewhere) and `Q ⊇ ⋃_{w' ∈ W'} Q_c(w')` (the read log of every enumerated run, which enumeration produces for
free). If `R ⊆ 𝒢_LP` is a support of `c` within `W'`, then `R ∪ (Q∖𝒢_LP)` supports `c` for the product of the declared
families on `𝒢_LP` and the universal family elsewhere. *Proof.* For such a `w`, let `w'` equal `w` on `𝒢_LP` and be
nominal elsewhere; `c(w') = c(w⁰)` by the enumeration; `w` agrees with `w'` on `Q ⊇ Q_c(w')`, so `c(w) = c(w')` by
Thm 1.8 applied at `w'`. ∎ For the box tests the same conclusion needs "every guard is constant on the box" (then
the trace, hence the set of slots read, is the nominal one); say so. Define `𝒢` as the slots read in any world of `W`.

**M2. Cor 1.9 is missing a hypothesis: no abort or refusal from a later phase (§1.6).** Definition 1.1 makes refusal a
value, and the corollary argues "the phases run unconditionally in sequence, so (NF) is also the control-dependence
closure". That ignores non-local exits. Under the universal family a backward or eps content can make a later step
raise or refuse, and then `init_std` is not emitted with its nominal value. ANATOMY E.9 already names one such path:
"`refusal` (P:165-187) turns an unsettled derivation into no rule at all". So as stated the table row
"multiplier, `init_std`: `Q_1 ∪ Q_4`" is not proved.
*Repair.* Add (NA): "for every content of the slots read in `P2..P5`, those phases terminate without raising, and
no later phase suppresses or replaces a field rendered from `P1` outputs"; or define the field by its slice
(per-field specification) and report a later-phase refusal as a derivation-level outcome. Either way it is one more
executed check beside (NF), and until then the row is conditional on it.
Also in that table: the clocks row is not a set. For the universal family Thm 1.8 gives `Q_1 ∪ Q_5` (reading
`σ is None` is a read of a `P1` output); "only through `σ is None`" needs either a proof that the flag is structural
or Prop 1.6 with a family.

**M3. (NF) is honestly marked as not established, but the list of backward → build edges is incomplete, and §0
understates the condition.** §0 says the phase rule holds "*if* three build-time backward reads are settled". By code
reading, the backward pass is not a phase after the solve block: every `evaluate_at` inside `settle()` runs it.
Chain: `evaluate_at` (S:4904) → `_evaluated` → `_evaluation` → `evaluate_with_shares` (S:6050-6056) →
`evaluate_resolved` → `_resolved` (S:6695), which calls `_backward` (S:6724, 6739) and `_attained_by_order`
(S:6746, itself a backward at S:1199), and then **re-sweeps the attained changes at the refined weak sets**
(S:6748-6752). `solved()` (S:4989-5019) reads that evaluation for `settled`, for the desiderata `violated` test and
for the stream changes it lowers into pins or removes from the order. I did not trace the data flow from
`ctx.attained_change` to `derivation.streams` (not executed), so this is a fourth *candidate* edge, but it sits on
the main loop of `P1`, not at build time. Corrected statement for §0 and §1.6: "(NF) is not established; at least
four candidate backward → `P1` edges exist, one of them the evaluation inside `settle`; as the code stands only the
schedule and renderer names (`P4`, `P5`) can leave `init_std`, and that too is conditional on (NF) and (NA) for those
phases, which is unexecuted." The sentence "The 10 schedule and 3 renderer names leave `init_std` and the
multiplier unconditionally" must lose "unconditionally".

**M4. `AW ⊊ L` and "`L` is strictly stronger than the corner, basis, re-validation and affine-witness tests" are
false as defined, for unions (§0, §2.6.4).** §2.6.4 defines `R` and `AW` through Thm 2.9, whose proof trees may
contain `split` and `empty` nodes (duals on arm rows). §2.6.2 defines `L` with `λ ≥ 0` **on common rows** only, and
§2.9 silently redefines `AW` as "LIFT that returns at the first unresolved stage". A union stage whose bound needs a
case split is certifiable by `C`, `R` and the §2.6.4 `AW`, and by no `L` certificate. The chain is proved only on a
single leaf, or when every stage bound is a `Proof.leaf` over common rows (true for all nine MLP-Adam stages).
*Repair.* Either restrict the table and §0 to that case, or define `L` with a proof tree per stage (each leaf node
gets the robust attainment check over `Ω`, each `empty` node the strict one); the soundness proof of Thm 2.11 goes
through unchanged with Thm 2.9 in place of the common-row inequality. Use one definition of `AW`.
Related, same section: Thm 2.7 a ("box in cell iff corners are") is a single-leaf statement. For a union the cell is
a union of leaf cells and is not convex, so the corner criterion is only necessary. `corners_mlp.py` lets each corner
pick its own leaf; its "0 disagreements with `AW`" is still valid evidence (AW ⇒ box in cell ⇒ corners, and the two
ends agree), but the text "Thm 2.7 a per leaf" should say that.

**M5. Prop 3.1 (M3), second half, is false as stated.** "A larger family never improves [a level] (Prop 1.4 e)."
Prop 1.4 e is about supports. The level also contains `credit(FA(X))`, and enlarging a family is exactly how an
adequacy becomes provable: §1.5 itself enlarges the CLT family to "LLN form up to deletion" so that "its adequacy is
a theorem". Corrected statement: "at fixed adequacy credits a larger family never improves a level; a larger family
can improve it only by raising the credit of its adequacy."

**M6. The conformance-miss rule is unsound as written (§3).** "By Thm 1.2, for every certified support `R_m`: some
premise of `R_m` ... is false." Thm 1.2 has three more hypotheses, so the correct contrapositive is: some member of
`prem_{R_m}(m)` is false, i.e. a premise of `R_m`, **or the family adequacy of a dropped premise, or the narrowing
certificate**, or (as the text says later) a credited claim or the bridge. If `FA(X)` is the false one then `X` is
false too, and every coefficient whose support contains `X`, or that dropped `X` with the same family, is affected;
the rule as written lets all of them keep their level.
*Repair.* Suspects := `R_m ∪ {FA(X), X : X ∉ R_m, FA(X) not proved} ∪ {NC_m if not Lean-checked}`; `c` is
`conformance-failed` iff every certified `prem_R(c)` contains a suspect. With no proved adequacy this degenerates to
today's rule, which is the honest outcome. Choosing one certified `Supp(m)` is sound (each one contains a false
member).

**M7. Prop 3.2 and "the deletion filter returns an inclusion-minimal certified support" need up-closure of the
implemented test, which is not proved.** "`L` is monotone: a certificate for `box_O` restricts to `box_{O'}`" is true
of the existence of certificates. `LIFT` as specified generates its cuts from samples of the current box and decides
"resolved" by a float LP with rationalisation (`limit_denominator(96)`), so its accepted family need not be an
up-set (observed up-closed on MLP-Adam: 16/16/16; that is NUMERICAL). Soundness is unaffected. Corrected statement:
define `𝓡(c)` as the up-closure of the sets the test accepted (sound by Prop 1.4 a); Prop 3.2 then says the
greedy returns the bottleneck optimum **over the sets it could have certified if the test is monotone**, and
otherwise a sound support with no optimality claim. Also `NC` in `prem_R` depends on `R` and is absent for `R = 𝒢`;
the proof of Prop 3.2 ignores it. State "all `NC_R` have one credit" or carry it in the proof.

## SHOULD-FIX

1. **Thm 2.11, statement.** The proof uses, and the statement omits: each lifted stage carries at least one upper
   cut from an exact solution of (★) and one exactly verified lower witness (else finiteness of `v_k(θ)` and
   `F_{k−1}(θ) ≠ ∅` are not available and `ζ(θ)` is undefined); `Ω` in the lower-cut check is the envelope before
   `w_k` is added. `NARROW`'s "require (★) on common rows" supplies the first; put both in the theorem.
2. **Cost of one `L` run (§2.8).** "At most `2K` witness LPs" holds on MLP-Adam (measured 12 = 9 + 3 and 11 = 9 + 2,
   reproduced). In general `find` recurses over the arms of every disjunction the witness does not robustly
   satisfy: worst case `∏_d |arms_d|` LPs per stage. Either count it or fix the arms from the nominal point and call
   the result less complete. The exact verification is one small LP over `Ω` per row and per witness once `Ω` is
   not a box; it is not counted.
3. **§0, enumeration.** "18 s on Llama dense for two binary names" is `4 × 4.6 s`, arithmetic on ANATOMY's
   `t_derive`, not a run; neither name has a declared family (ANATOMY: `activation alignment` "not even declared"),
   and the engine has no interface to run an alternative world. Say "arithmetic; families and the flip interface do
   not exist". P166 rejected release timings without occurrence groups.
4. **§0 should say what `D` is.** The status theorem is about the specification (exact union lex-max, fixed pins
   and order per solve), not about an engine run in the true world (P305 c; §2.4 says it, §0 does not), and the
   box algorithm certifies **one solve given its pins, order and mode**. Until the settle / order / mode guards are
   shown constant on the box (§2.7 "OPEN", §5 items 6 and 11), Thm 1.5 puts every `P1` name back on every field. §0
   reads as if the algorithm narrowed engine coefficients.
5. **§1.5, "its adequacy is a theorem (GIVEN, P166 d), not an assumption".** P166 d gives the premise-free upper
   bound (triangle inequality). The adequacy of "LLN form up to deletion" for the *sharp* reading also assumes that a
   failed premise changes only the RHS of its own rows (fixed normals, a power-law exponent exists, occurrences
   bound to rows), and with independent occurrences the family is the product over occurrences. Label: PROVED
   conditional on occurrence binding and on that locality; not unconditional.
6. **§3.1, kind 3 ("not truth-apt").** Moving `traced power laws along width`, `nondegenerate reads` and policy names
   out of every coefficient's weakest link is a status decision, and `traced power laws` asserts something about the
   network. It is hedged ("only by explicit classification") but missing from §5 item 9's list of decisions for the
   orchestrator. Add it there.
7. **Thm 2.12 H1 is weak co-NP-hardness.** PARTITION with binary `a_i` puts large coefficients in the normals; the
   engine's normals are small. H2 (coefficients 2, 8, 7/2, 3) is strong. "The frontier is sharp on both axes" should
   say this.
8. **§2.3.3.** "Then `V_{kg} = 0`" needs the group nested (`B_{·g} ≥ 0`) and the pins independent of `θ_g`; with a row
   of `B_{ig} < 0` carrying a multiplier the form moves.
9. **§2.4, pruning.** "A pruning step that fails on the box is undone (the arm returns)": the stage trees then have
   no child for the returned arm; a new tree is needed or the groups go back. Say which.
10. **§2.6.4 "Strongest statements that are proved" (2).** The first half (per-stage exactness of `LP_res` up to
    affine selection, single leaf, exact LP) is proved; "any staged method ... can at best work on the convex hull" is
    HEURISTIC.
11. **Thm 1.5, last sentence.** "A field's support is contained in the union" should read "the union is a support".
12. **Thm 2.7 a** needs `box_O` bounded (no corners with `u_g = +∞`); §2.3.3 covers that case separately.
13. **Pseudocode, last line.** "guards, fallback, pruning: re-validate ...; on failure put the groups back" is not
    implementable as written (which groups; the re-check after putting back). It is the part §5 lists as open, so
    mark the line OPEN in the pseudocode.

## VERIFIED (how)

| Item | Verdict | How |
|---|---|---|
| Def 1.1, Thm 1.2, Thm 1.3 | VERIFIED | Re-derived. Not circular: `FA` is defined from "correct content", independent of `c`. The document says clearly that `FA(X)` replaces a dropped `X`, is charged with its own credit, and that a wrong family voids the theorem. With `FA` stated the level stays `stated`: the user-facing sentence is "proven if its own premises, the adequacies of the dropped ones and the certificate are proven". Subject to M1 (slots read off the nominal run) |
| Prop 1.4 a-g | VERIFIED | Each part re-derived; (c), (f) by hand |
| Thm 1.5, Prop 1.6 | VERIFIED | Re-derived |
| Prop 1.7 and the `E` / `S` decision | VERIFIED as mathematics; the decision is correctly listed as the orchestrator's | Toy checked by hand. See SHOULD-FIX 5 |
| Thm 1.8 | VERIFIED as stated (deterministic adaptive reader; memo hits must replay reads) | Induction re-derived |
| Cor 1.9 | GAP (M2, M3) | (NF) is labelled unestablished, which is honest; hypothesis (NA) missing; edge list incomplete |
| Thm 2.2, 2.3, Cor 2.4 | VERIFIED | Re-derived line by line: signed `η` is harmless because earlier stage values enter as equalities; attainment on the whole prefix is the equality clause of 2.3 a; free variables and non-pointed polyhedra are never used (`F_K = T_Λ` is a face); ties are handled by `S⁺` being a union over stages. `toys.py` T1 rerun (1800 pairs) |
| Thm 2.5 and the segment algorithm | VERIFIED | Re-derived, count `2N − 1` included |
| Thm 2.6 | VERIFIED | On one cell the field is affine, so `N(c)` is a support and each member is in the core: the least support, unique, for rendered fields too (cancellation is in `r·V`) |
| Thm 2.7 | VERIFIED on a single leaf | See M4 for unions, SHOULD-FIX 12 |
| Thm 2.8 (1-4) | VERIFIED | Re-derived; T2 rerun |
| Thm 2.9, 2.10 | VERIFIED, conditional on the Lean lemmas it cites | `boundOk` / `emptyOk` / `proofOk` in `formal/TensorEngine/Proofs/Solver/Check.lean` read: the third conjunct is the only bound-dependent one, and it is the inequality the theorem maximises. The file is under `Proofs/`, not `Solver/Check.lean` |
| Thm 2.11 | VERIFIED (with SHOULD-FIX 1) | Proof read line by line: every world's true stage value satisfies each upper cut (weak duality at a lex optimum), each lower cut (the witness lies in `F_{k−1}(θ)`), each Farkas cut; a resolved certificate holds for every `ζ ∈ Ω`, in particular at `ζ(θ)`, where the constraint set of `φ_k` is the true face. Counterexample search: `fuzz_L.py`, 2 864 random lex LPs (4 variables, 2 groups, two-sided and one-sided boxes, 0-2 disjunctions), 1 013 lifted stages, 285 later stages resolved free of `w`, 67 475 exact grid solves: 0 violations of a form, a cut, or finiteness. P153's toy: `x ≤ a, x+y ≤ 1, y ≤ 1` gives `y = 1 − a`; with `x` lifted (`x ≤ a, x ≤ b`) `L` returns `y = 1 − w_x` on `[0,1]²`, lifts `y` on `[−1,1]²`, and returns `y = 1` only on `[−1,0]²`, where it is true |
| P153 controls against `L` | VERIFIED | Over all 64 subsets no `L`-certified set for `μ[W_h1]` lacks `U` or `T` and none for `σ[W_h1]` lacks `T` or `V` (16 certified sets each = the supersets of the exact supports). `controls_mlp.py` rerun: row 16 at −2 leaves the cell although it carries no multiplier; `T` has coefficient −1 in `σ[W_h1]` |
| MLP-Adam table | VERIFIED (NUMERICAL-exact) | Rerun, identical: `AW` `{P,B}`, `{P,B,T,V}`, `{P,B,T,U,V}` (16 / 4 / 2 sets); `L` `{P,B}`, `{T,V}`, `{T,U}` (16 / 16 / 16); full-box pass with corner cuts resolves six stages, with axis cuts stops at `μ[W_h1]`. Stored `u0_l*` duals equal the nominal re-solve |
| Corner-sampled versus axis-sampled cuts | VERIFIED sound | Any exact solution of (★) is a valid cut wherever it was sampled; fewer cuts only enlarge `Ω`. The polynomial variant is sound and less complete, as the document says |
| Thm 2.12 H1 | VERIFIED (weak hardness) | Duality, both directions and the rounding bound re-derived; small instances rerun |
| Thm 2.12 H2 | VERIFIED | Coding (`y_{2i} ≤ 7/16` or `≥ 9/16`), `f(½) = 0`, the `p_i < 1/6`, `c_j > ½` rounding and nestedness re-derived; instances rerun. Membership in co-NP is correctly labelled sketched |
| Separations i-iv | VERIFIED | By hand and rerun |
| Prop 2.13, 2.14 | VERIFIED | Table arithmetic checked. 2.14 is exact only relative to the enumerated family and to M1 |
| Prop 3.1 M1, M2 | VERIFIED | M3 second half: M5 |
| Prop 3.2 | VERIFIED given an up-closed `𝓡(c)` and one `NC` credit | M7. The level is the best over the supports the test certified, not over all supports, and that is sound |
| Contradictions with P153 / P166 / P305 | none found | Common-row duals (not `Certificate.steps`); guard and fallback kept in `C`; rendered-field composition; gauge level outside proved; `E`, `T` stated one-sided. SHOULD-FIX 3 and 4 touch P166's and P305's "rejected" lists |

## Labels the main results deserve

- Thm 1.2, 1.3, Prop 1.4, Thm 1.5, Prop 1.6: **PROVED**.
- Thm 1.8: **PROVED**. Cor 1.9: **PROVED under (NF) and (NA), both unestablished**; phase table **CONDITIONAL**.
- Thm 2.2-2.6, 2.8: **PROVED**. Thm 2.7: **PROVED (single leaf)**. Thm 2.9-2.10: **PROVED modulo the cited Lean lemmas**.
- Thm 2.11: **PROVED** (statement to carry its two hypotheses), plus **NUMERICAL** support from the fuzz.
- Test order: `B ⊊ AW`, `C ⊆ R ⊆ AW`, `L ⊊ E`: **PROVED**; `AW ⊊ L`: **PROVED on a single leaf / common-row stage
  bounds only**.
- Thm 2.12: H1 **PROVED (weakly co-NP-hard)**, H2 **PROVED**, membership **SKETCHED**.
- MLP-Adam table: **NUMERICAL-exact**, reproduced.
- Prop 2.13: **PROVED**. Prop 2.14: **PROVED** relative to the declared family; its release cost **arithmetic, not run**.
- Prop 3.1: M1, M2 **PROVED**; M3 **FALSE as stated** (M5). Prop 3.2: **PROVED under up-closure** (M7).
- Conformance rule: **WRONG as stated** (M6), repair given.
- §2.9 pseudocode: implementable for `LIFT` / `CONST` / the deletion loop; the guard line is **OPEN**.
