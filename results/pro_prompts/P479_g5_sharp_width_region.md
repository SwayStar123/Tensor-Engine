# P479 — G5: the sharp width region for transposes beyond bounded Stein ratios

Please give complete proofs or explicit counterexamples, with every key step. For each target give a verdict: **PROVED**
(with exactly the hypotheses used), **REFUTED** (with a concrete counterexample and the strongest true replacement), or
**OPEN** (with what you could show). Aim for the complete end-goal theorem, not the next increment, and go further where
the mathematics leads: find the characterisation rather than a sufficient condition, and say what the most valuable next
result is. The givens are refereed: use them, do not re-derive them. Targets are ordered by value.

## 1. Setting and givens (read these files; they are part of this prompt)

All paths are under `D:/MyStuff/Programming/Python/AI/projects/Tensor Engine/`.

- Program class: `results/pro_prompts/P449_tp_master_theorem_leftovers.md` §1 (NETSOR⊤⁺, Borel maps, moment feedback,
  scalar maps continuous at the limit), on VarDim widths: dimension classes c ∈ C with widths n_c, matrices
  W/√(source width) (Convention II: per-orientation normalisation), unbalanced schedules allowed.
- Stein refocusing trees, right-node sets, refocusing monomials M_T(n) = ∏_{w∈Right(T)} √(n_{o_in(w)}/n_{o_out(w)}),
  the region U_R(𝒫), Theorem 7.1 (sufficiency on U_R), 7.1-Nec (per-edge and monomial necessity: M_T → ∞ makes a linear
  moment-free witness non-tight), CE 7.6 (Borel decoder), CE 7.7 / Example Y (self-cancelling edges, M_T ≡ 1), and 7.3
  (Convention I companions): `results/lead136/givens/P449d2-neon.md` with `P449d2-referee.md` and
  `P449d2-referee-neon.md`.
- P454 T7: `results/pro_answers/P454-astra.md`, `P454-sol.md`, judged by `P454-referee-opus.md` (use its verdicts).
  Established there: the two-use slice iff log(1+γ) = o(log ν) for all Borel gates and readouts (S14, A22); on
  subpower schedules (max n_c/ν = ν^{o(1)}) every polynomial program tracks (A18); feedback makes the direct edge
  necessary (S15); with a terminal moment and a continuous scalar map every unbounded M_T obstructs tracking (A19); a
  decoder on Y makes an indirect edge necessary (A20, S18); hoisting of in(k) = ∅ uses (A21); exact tracking test for
  polynomial programs, W₂ − 2LW₁ + L² → 0 (A16); the Dyck region {max_T M_T ≤ R} is the exact tightness region for
  affine moment-free bodies with polynomial tests (A15, with fixes). A17 (polynomial branching and polynomial feedback)
  is a sketch whose link-tree/head invariant is unproved.
- What Lean proves today: `docs/formalization.md` in the worktree `.claude/worktrees/tp-master-g-abd6b2/`, G5 section,
  "Directed widths" (input normalisation with bounded input/output ratios on Stein edges: rigidity, rank stability,
  exact/hybrid tails, uniform a.s. tracking on polynomial lattices) and "Obstructions"
  (`vardim_stein_direct_necessity`, `vardim_stein_monomial_necessity`: moment-free failures of tightness, not of
  moving-centre tracking).

## 2. Targets

**T1 (main). Borel moment-free sufficiency on the Dyck region.** For moment-free programs with Borel polynomially
bounded gates and any transposes, prove every-order tracking of the moving centre (O(ν^-s) failure at fixed tolerance
for every s, ν = min width) of every Borel polynomially bounded test on {n : max_T M_T(n) ≤ R}, uniformly over the
region. P454 notes the obstruction: polynomial approximation of a Borel body fails because an approximation error at a
return can be multiplied by one unbounded ratio even when its matched monomial is bounded; a cancellation estimate
stable under Borel approximation in the forest proof is what is missing. Either prove it or give the counterexample and
the exact replacement region.

**T2. The exact tracking region.** For the moment-free Borel class, characterise the schedules on which every program
in the class (and, separately, a fixed program) tracks its moving centre at every order: tightness is governed by M_T,
but tracking is not (A18: subpower schedules track everywhere). Conjecture to test: a fixed program tracks iff every
refocusing monomial of its non-cancelling trees is ν^{o(1)} along the schedule, and tracks at every order iff that holds
with a polynomial margin. Prove necessity for general Borel programs (not only the linear witness), i.e. a
moving-centre converse.

**T3. The feedback class.** With moment feedback and continuous scalar maps, A19 makes {M_T bounded} necessary. Prove
sufficiency of {max_T M_T ≤ R} for the Borel feedback class under the standing hypotheses of the VarDim Borel feedback
theorems (exact reconstruction at zero pivots, H1 after reconstruction, regular scalars), so that the Dyck region is the
exact region for that class. Give an independent complete proof of A17's link-tree/head invariant, or replace it.

**T4. Information patterns.** Classify when a row tag plus intervening scalar reads makes an indirect or cancelling
edge necessary (CE 7.6, A20, S18 versus A21), as far as the mathematics allows: a structural criterion on the program
graph and its scalar reads.

## 3. Output

Write your answer to `.claude/worktrees/tp-master-g-abd6b2/results/pro_answers/P479-opus.md` (create it; overwrite nothing else). Start with a verdict table,
then one section per target with complete proofs. For each PROVED item add a short "Lean plan": the statement in the
vocabulary of the Lean files named in `docs/formalization.md` (VarDim Borel feedback, `Proofs/BorelFeedback/VarDim/`,
`Proofs/VardimRate/BorelTails/`), the lemmas Lean lacks (Mathlib has no Nelson hypercontractivity; say if a weaker tool
suffices), and an estimate in lines. Mark every step that relies on an unrefereed claim. Do not run lean, lake, pytest
or any heavy computation; small numeric sanity checks in Python with widths ≤ 10⁴ are fine. Do not edit any repository
file other than your answer, and do not kill processes you did not start.
