/- An executed program against its frozen program, row functional by row functional (the Adam limits `AdamMlp`,
   `AdamBatch`, `NormAdamExec`, `AttentionAdam.Prog`). Their executed inputs read outer events, per-row averages
   (1/n) Σ_j Q(R_i, R_j), not only scalar moments, so they are not `xM` programs and `frozen_close` (inputs
   φ(m; row) stable along the frozen arrays) does not apply; this is its form for row functionals of rows and events.

   Two width-indexed programs on the same matrices have rows A, A' and events Z, Z' (the frozen program's events read
   the limit moments). A row functional q is close (`RowClose`) when q(A_i, Z_i) − q(A'_i, Z'_i) → 0 in mean square.
   Closeness is closed under sums, constants and Lipschitz maps. When the second rows obey the LLN for a class P of
   row functionals whose limit values are measurable with polynomial growth (`RowsLLN P`: `GenPL` for a frozen
   program with pseudo-Lipschitz nonlinearities, `frozen_rows_lln`; piecewise functionals for one with steps,
   `NonSmooth.frozen_rows_lln_pw`), it is also closed under products with a bounded close factor and with close
   random scalars (`rowClose_mul_bdd`, `rowClose_mul_scl`, `rowClose_mul_lip`), and under the unit step of a
   functional whose limit has no atom at 0 (`rowClose_heav`); averages of products of two close factors converge
   together (`avg_mul_close`); an outer event, whose frozen value is its limit, is close once the row it reads is
   (`RowsLLN.outer_close`); and degree-1 averages of close row functionals converge to the limit
   (`RowsLLN.avg_transfer`).

   **`rows_close`**: if both programs' inputs are one row functional φ_k of the rows and events, and φ_k is close
   whenever the columns below k are (the inputs are stable along the frozen program), every column is close (by
   `Stab.gvars_msClose`, as `frozen_close`). -/
import TensorEngine.Proofs.Programs.Degenerate.FrozenRows
import TensorEngine.Proofs.Programs.InProb.Outer
import TensorEngine.Proofs.Programs.InProb.Scalar
import TensorEngine.Proofs.Programs.InProb.Trunc
import TensorEngine.Proofs.Programs.NonSmooth.Tent
import TensorEngine.Proofs.Programs.Outer.Basic

open MeasureTheory Finset

noncomputable section

namespace TensorEngine.Programs.GenX

open Stab InProb NonSmooth
open Limits (PseudoLipschitz)

/-- A row functional: a function of a row's G-vars and events. -/
abbrev RowFn : Type := (ℕ → ℝ) → (ℕ → ℝ) → ℝ

/-- Width-indexed rows (or events) of a program. -/
abbrev Rows (M : ℕ) : Type := (n : ℕ) → (Idx M n → ℝ) → Fin n → ℕ → ℝ

variable {M : ℕ}

/-- q on the rows A with events Z. -/
abbrev rowVal (A Z : Rows M) (q : RowFn) : RVec M := fun n Ws i => q (A n Ws i) (Z n Ws i)

/-- The average of q over the rows. -/
abbrev rowAvg (A Z : Rows M) (q : RowFn) : RV M := fun n Ws => (∑ i, q (A n Ws i) (Z n Ws i)) / n

/-- q is close in mean square on the rows (A, Z) and (A', Z'). -/
def RowClose (A Z A' Z' : Rows M) (q : RowFn) : Prop := Close (rowVal A Z q) (rowVal A' Z' q)

/-- The rows A with events Z obey the LLN for the row functionals of the class P, with the limit row (U, Zs) under
    N(0, I_K), along which every functional of P is measurable with polynomial growth. -/
structure RowsLLN (P : RowFn → Prop) (A Z : Rows M) {K : ℕ} (U Zs : (Fin K → ℝ) → ℕ → ℝ) : Prop where
  lln : ∀ {D : ℕ} (q : Fin D → RowFn), (∀ d, P (q d)) → ∀ (f : (Fin D → ℝ) → ℝ) {Lf : ℝ} {pf : ℕ},
    PseudoLipschitz f Lf pf → CvP (matsLaw _) (fun n Ws => (∑ i, f fun d => q d (A n Ws i) (Z n Ws i)) / n)
      (∫ ξ, f (fun d => q d (U ξ) (Zs ξ)) ∂(stdPi K))
  pb : ∀ q, P q → PB fun ξ => q (U ξ) (Zs ξ)

/-- `GenPL` functionals of a pseudo-Lipschitz limit row are measurable with polynomial growth. -/
lemma genPL_pb {K : ℕ} {U Zs : (Fin K → ℝ) → ℕ → ℝ} (hU : ∀ b, Plx fun ξ => U ξ b) (hZ : ∀ e, Plx fun ξ => Zs ξ e)
    (q : RowFn) (hq : GenPL q) : PB fun ξ => q (U ξ) (Zs ξ) := by
  obtain ⟨L, p, hpl⟩ := (hq _ _ _ hU hZ).pl
  exact PB.of_pl hpl

variable {A Z A' Z' : Rows M}

/-! ### The calculus -/

section Calc

variable {q q' : RowFn}

lemma rowClose_add (hq : RowClose A Z A' Z' q) (hq' : RowClose A Z A' Z' q') :
    RowClose A Z A' Z' fun u z => q u z + q' u z :=
  close_add (X := rowVal A Z q) (X' := rowVal A' Z' q) (Y := rowVal A Z q') (Y' := rowVal A' Z' q') hq hq'

lemma rowClose_sub (hq : RowClose A Z A' Z' q) (hq' : RowClose A Z A' Z' q') :
    RowClose A Z A' Z' fun u z => q u z - q' u z :=
  close_sub (X := rowVal A Z q) (X' := rowVal A' Z' q) (Y := rowVal A Z q') (Y' := rowVal A' Z' q') hq hq'

lemma rowClose_const_mul (hq : RowClose A Z A' Z' q) (a : ℝ) : RowClose A Z A' Z' fun u z => a * q u z :=
  close_const_mul (X := rowVal A Z q) (X' := rowVal A' Z' q) hq a

lemma rowClose_mul_const (hq : RowClose A Z A' Z' q) (a : ℝ) : RowClose A Z A' Z' fun u z => q u z * a := by
  simpa only [mul_comm _ a] using rowClose_const_mul hq a

lemma rowClose_div_const (hq : RowClose A Z A' Z' q) (a : ℝ) : RowClose A Z A' Z' fun u z => q u z / a := by
  simpa only [div_eq_mul_inv] using rowClose_mul_const hq a⁻¹

lemma rowClose_comp (hq : RowClose A Z A' Z' q) {g : ℝ → ℝ} (hg : Lip g) : RowClose A Z A' Z' fun u z => g (q u z) := by
  obtain ⟨L, -, hL⟩ := hg
  exact close_lip (X := rowVal A Z q) (X' := rowVal A' Z' q) hq hL

lemma rowClose_vec {t : ℕ} {Q : Fin t → RowFn} (h : ∀ r, RowClose A Z A' Z' (Q r)) {g : (Fin t → ℝ) → ℝ} {L : ℝ}
    (hg : ∀ x y, |g x - g y| ≤ L * ‖x - y‖) : RowClose A Z A' Z' fun u z => g fun r => Q r u z :=
  close_vec_lip (X := fun r => rowVal A Z (Q r)) (X' := fun r => rowVal A' Z' (Q r)) h hg

lemma rowClose_const (a : ℝ) : RowClose A Z A' Z' fun _ _ => a := close_refl _

lemma rowClose_fsum {ι : Type*} (s : Finset ι) {Q : ι → RowFn} (h : ∀ r ∈ s, RowClose A Z A' Z' (Q r)) :
    RowClose A Z A' Z' fun u z => ∑ r ∈ s, Q r u z := by
  classical
  induction s using Finset.induction_on with
  | empty =>
      simp only [Finset.sum_empty]
      exact rowClose_const 0
  | insert j s hj ih =>
      simp_rw [Finset.sum_insert hj]
      exact rowClose_add (h j (mem_insert_self j s)) (ih fun r hr => h r (mem_insert_of_mem hr))

lemma rowClose_sum {ι : Type*} [Fintype ι] {Q : ι → RowFn} (h : ∀ r, RowClose A Z A' Z' (Q r)) :
    RowClose A Z A' Z' fun u z => ∑ r, Q r u z :=
  rowClose_fsum _ fun r _ => h r

/-- An event equal on every row to a random scalar, the scalars converging together. -/
lemma rowClose_ev {e : ℕ} {α α' : RV M} (h : CvP (matsLaw _) (fun n Ws => α n Ws - α' n Ws) 0)
    (he : ∀ n Ws i, Z n Ws i e = α n Ws) (hi : ∀ n Ws i, Z' n Ws i e = α' n Ws) :
    RowClose A Z A' Z' fun _ z => z e := by
  rw [RowClose, Close, msToZero_iff]
  have h2 : CvP (matsLaw M) (fun n Ws => (α n Ws - α' n Ws) * (α n Ws - α' n Ws)) 0 :=
    CvP.zero_of_le_mul h (bdd_of_toZero h) fun n Ws => le_of_eq (abs_mul _ _)
  refine Rate.CvI.zero_of_abs_le_abs Rate.rateClosed_probRate h2 fun n Ws => ?_
  rw [abs_of_nonneg (ms_nonneg _)]
  refine (ms_le_sq_of_abs_le (B := |α n Ws - α' n Ws|) fun i => by
    show |Z n Ws i e - Z' n Ws i e| ≤ _
    rw [he, hi]).trans ?_
  rw [sq_abs, ← sq]
  exact le_abs_self _

end Calc

/-! ### With the LLN on the second rows -/

namespace RowsLLN

variable {P : RowFn → Prop} {K : ℕ} {U Zs : (Fin K → ℝ) → ℕ → ℝ} (h : RowsLLN P A' Z' U Zs)
include h

-- q is inferred from `hq`: unifying the expected type first loops on `?q (A' n Ws i) (Z' n Ws i)` (not a pattern)
@[elab_without_expected_type]
lemma avg {q : RowFn} (hq : P q) {f : ℝ → ℝ} (hf : Plx fun v : Fin 1 → ℝ => f (v 0)) :
    CvP (matsLaw _) (fun n Ws => (∑ i, f (q (A' n Ws i) (Z' n Ws i))) / n)
      (∫ ξ, f (q (U ξ) (Zs ξ)) ∂(stdPi K)) := by
  obtain ⟨L, p, hpl⟩ := hf.pl
  exact h.lln (fun _ : Fin 1 => q) (fun _ => hq) (fun v => f (v 0)) hpl

@[elab_without_expected_type]
lemma toConst_avg {q : RowFn} (hq : P q) : CvP (matsLaw _) (rowAvg A' Z' q) (∫ ξ, q (U ξ) (Zs ξ) ∂(stdPi K)) :=
  h.avg hq (f := id) (plx_coord 0)

@[elab_without_expected_type]
lemma msBdd {q : RowFn} (hq : P q) : MsBdd (rowVal A' Z' q) :=
  (h.avg hq (f := fun x => x ^ 2) (by simpa [sq] using (plx_coord (0 : Fin 1)).mul (plx_coord (0 : Fin 1)))).bdd

@[elab_without_expected_type]
lemma bdd4 {q : RowFn} (hq : P q) : Bdd4 (rowVal A' Z' q) :=
  (h.avg hq (f := fun x => x ^ 4) (by
    have h2 := (plx_coord (0 : Fin 1)).mul (plx_coord (0 : Fin 1))
    exact LocPL.congr (fun _ v => by ring) (h2.mul h2))).bdd

/-- A close row times a bounded close factor. -/
lemma rowClose_mul_bdd {q r : RowFn} (hq : RowClose A Z A' Z' q) (hr : RowClose A Z A' Z' r) (hqPL : P q)
    {B : ℝ} (hB : 0 ≤ B) (hrB : ∀ u z, |r u z| ≤ B) : RowClose A Z A' Z' fun u z => q u z * r u z :=
  close_mul_bdd (X := rowVal A Z q) (X' := rowVal A' Z' q) (Y := rowVal A Z r) (Y' := rowVal A' Z' r) hq hr hB
    (fun _ _ _ => hrB _ _) (fun _ _ _ => hrB _ _) (h.bdd4 hqPL)

/-- A close row times a close random scalar σ read from the events. -/
lemma rowClose_mul_scl {q : RowFn} (hq : RowClose A Z A' Z' q) (hqPL : P q) {σ : (ℕ → ℝ) → ℝ} {α α' : RV M}
    (hα : SCl α α') (he : ∀ n Ws i, σ (Z n Ws i) = α n Ws) (hi : ∀ n Ws i, σ (Z' n Ws i) = α' n Ws) :
    RowClose A Z A' Z' fun u z => σ z * q u z := by
  have hc := close_scl (X := rowVal A Z q) (X' := rowVal A' Z' q) hα hq (h.msBdd hqPL)
  unfold RowClose
  refine close_of_eq (Y := fun n Ws i => α n Ws * rowVal A Z q n Ws i)
    (Y' := fun n Ws i => α' n Ws * rowVal A' Z' q n Ws i) ?_ ?_ hc
  · funext n Ws i
    exact congrArg (· * _) (he n Ws i)
  · funext n Ws i
    exact congrArg (· * _) (hi n Ws i)

/-- A close row times g of an event that is a random scalar on the first rows converging to its value on the second
    rows, g Lipschitz. -/
lemma rowClose_mul_lip {q : RowFn} (hq : RowClose A Z A' Z' q) (hqPL : P q) {e : ℕ} {α : RV M} {a : ℝ}
    (hα : CvP (matsLaw _) α a) (he : ∀ n Ws i, Z n Ws i e = α n Ws) (hi : ∀ n Ws i, Z' n Ws i e = a)
    {g : ℝ → ℝ}
    (hg : Lip g) : RowClose A Z A' Z' fun u z => g (z e) * q u z := by
  obtain ⟨L, hL0, hL⟩ := hg
  exact h.rowClose_mul_scl hq hqPL
    ((SCl.of_toConst ((hα.sub (CvP.const a)).congr_lim (sub_self a)) (CvP.const a)).lip hL0 hL)
    (fun n Ws i => by rw [he])
    fun n Ws i => by rw [hi]

/-- **Closeness through a step**: the unit step of a close row functional whose limit has no atom at 0 is close (the
    tent averages of the second rows converge to E tent_δ(limit), small for small δ; `ms_heav_le`). -/
lemma rowClose_heav {q : RowFn} (hq : RowClose A Z A' Z' q) (hqP : P q)
    (h0 : stdPi K {ξ | q (U ξ) (Zs ξ) = 0} = 0) : RowClose A Z A' Z' fun u z => heav (q u z) := by
  rw [RowClose, Close, msToZero_iff]
  intro ε hε
  obtain ⟨δ, hδ, hint⟩ := exists_tent_small (μ := stdPi K) (h.pb q hqP).1 h0 (ε := ε / 4) (by positivity)
  have hA := h.avg hqP (f := tent δ) ((plx_coord 0).comp (lip_tent hδ)) (ε / 4) (by positivity)
  have hB := (msToZero_iff.1 hq) (ε * δ ^ 2 / 2) (by positivity)
  refine tendsto_measure_zero_of_subset (fun n Ws hW => ?_) hA hB
  by_contra hcon
  simp only [Set.mem_union, Set.mem_ofPred_eq, not_or, not_le, sub_zero] at hcon hW
  obtain ⟨h1, h2⟩ := hcon
  rw [abs_of_nonneg (ms_nonneg _)] at hW h2
  have hk := ms_heav_le (n := n) hδ (rowVal A Z q n Ws) (rowVal A' Z' q n Ws)
  have h3 := (abs_lt.1 h1).2
  have h4 : ms (fun i => rowVal A Z q n Ws i - rowVal A' Z' q n Ws i) / δ ^ 2 < ε / 2 := by
    rw [div_lt_iff₀ (by positivity)]
    linarith
  linarith

/-- Averages of products of two close row functionals converge together (no boundedness). -/
@[elab_without_expected_type]
lemma avg_mul_close {q r : RowFn} (hq : RowClose A Z A' Z' q) (hr : RowClose A Z A' Z' r) (hqP : P q) (hrP : P r) :
    CvP (matsLaw _)
      (fun n Ws => rowAvg A Z (fun u z => q u z * r u z) n Ws - rowAvg A' Z' (fun u z => q u z * r u z) n Ws) 0 :=
  InProb.avg_mul_close (X := rowVal A Z q) (X' := rowVal A' Z' q) (Y := rowVal A Z r) (Y' := rowVal A' Z' r) hq hr
    (h.msBdd hqP) (h.msBdd hrP)

/-- An outer average of close rows (the executed one) is close to its limit F(R'_i) at the second rows. -/
theorem outer_close_vec {D : ℕ} {R : Fin D → RowFn} (hRP : ∀ d, P (R d)) (hR : ∀ d, RowClose A Z A' Z' (R d))
    {Q : (Fin D → ℝ) → (Fin D → ℝ) → ℝ} (hQ : ∃ L B, 0 ≤ L ∧ 0 ≤ B ∧ OuterLipT Q L B)
    (hreg : ∃ B L, 0 ≤ L ∧ Outer.Regular Q B L) :
    Close (fun n Ws i => (∑ j, Q (fun d => R d (A n Ws i) (Z n Ws i)) (fun d => R d (A n Ws j) (Z n Ws j))) / n)
      (fun n Ws i => Outer.outerLim (stdPi K) (fun ξ d => R d (U ξ) (Zs ξ)) Q
        (fun d => R d (A' n Ws i) (Z' n Ws i))) := by
  obtain ⟨L, B, hL, hB, hQ⟩ := hQ
  obtain ⟨B', L', -, hreg⟩ := hreg
  have h1 := close_outer (R := fun n Ws i d => R d (A n Ws i) (Z n Ws i))
    (R' := fun n Ws i d => R d (A' n Ws i) (Z' n Ws i)) hL hB hQ hR fun d => h.msBdd (hRP d)
  obtain ⟨hmeas, hmom⟩ := integrable_sq_of_pb (Φ := fun ξ d => R d (U ξ) (Zs ξ)) fun d => h.pb _ (hRP d)
  exact h1.trans (Outer.outer_lln (stdPi K) (fun ξ d => R d (U ξ) (Zs ξ)) hmeas.aemeasurable hmom
    (fun n Ws i d => R d (A' n Ws i) (Z' n Ws i)) (fun f Lf hf ε hε => h.lln R hRP f hf ε hε) Q hreg)

/-- An outer event, the executed average (1/n) Σ_j Q(R_i, R_j) and the frozen value its limit E Q(R_i, R*), is close
    once the row R it reads is. -/
theorem outer_close {D : ℕ} {R : Fin D → RowFn} (hRP : ∀ d, P (R d)) (hR : ∀ d, RowClose A Z A' Z' (R d))
    {Q : (Fin D → ℝ) → (Fin D → ℝ) → ℝ} (hQ : ∃ L B, 0 ≤ L ∧ 0 ≤ B ∧ OuterLipT Q L B)
    (hreg : ∃ B L, 0 ≤ L ∧ Outer.Regular Q B L) {e : ℕ}
    (hE : ∀ n Ws i, Z n Ws i e = (∑ j, Q (fun d => R d (A n Ws i) (Z n Ws i)) (fun d => R d (A n Ws j) (Z n Ws j))) / n)
    (hI : ∀ n Ws i, Z' n Ws i e = Outer.outerLim (stdPi K) (fun ξ d => R d (U ξ) (Zs ξ)) Q
      (fun d => R d (A' n Ws i) (Z' n Ws i))) :
    RowClose A Z A' Z' fun _ z => z e := by
  refine close_of_eq ?_ ?_ (h.outer_close_vec hRP hR hQ hreg)
  · funext n Ws i
    exact hE n Ws i
  · funext n Ws i
    exact hI n Ws i

/-- **Degree-1 averages of vectors close to the second rows' row functionals converge to the limit.** -/
theorem avg_transfer_of_close {D : ℕ} {q : Fin D → RowFn} (hq : ∀ d, P (q d))
    {X : (n : ℕ) → (Idx M n → ℝ) → Fin n → Fin D → ℝ}
    (hc : ∀ d, Close (fun n Ws i => X n Ws i d) (fun n Ws i => q d (A' n Ws i) (Z' n Ws i)))
    {f : (Fin D → ℝ) → ℝ} {L : ℝ} (hf : PseudoLipschitz f L 1) :
    CvP (matsLaw _) (fun n Ws => (∑ i, f (X n Ws i)) / n) (∫ ξ, f (fun d => q d (U ξ) (Zs ξ)) ∂(stdPi K)) :=
  avg_limit_transfer (fun n Ws i d => q d (A' n Ws i) (Z' n Ws i)) X (fun d => msToZero_comm.1 (hc d)) _
    (h.lln q hq (fun v => ‖v‖ ^ 2) pseudoLipschitz_normSq) hf _ (h.lln q hq f hf)

/-- **Degree-1 averages of close row functionals converge to the limit.** -/
theorem avg_transfer {D : ℕ} {q : Fin D → RowFn} (hq : ∀ d, P (q d)) (hc : ∀ d, RowClose A Z A' Z' (q d))
    {f : (Fin D → ℝ) → ℝ} {L : ℝ} (hf : PseudoLipschitz f L 1) :
    CvP (matsLaw _) (fun n Ws => (∑ i, f fun d => q d (A n Ws i) (Z n Ws i)) / n)
      (∫ ξ, f (fun d => q d (U ξ) (Zs ξ)) ∂(stdPi K)) :=
  h.avg_transfer_of_close hq hc hf

/-- **A bounded Lipschitz map of sums of products of close row functionals is close**, no boundedness of the factors
    (the Adam map of a gradient Σ_p l_p r_p; the products of two unbounded close rows are not close in mean square,
    `InProb.close_lip_bdd_mul`). -/
theorem rowClose_lip_sum_mul {t N : ℕ} {q r : Fin t → Fin N → RowFn}
    (hq : ∀ s p, RowClose A Z A' Z' (q s p)) (hr : ∀ s p, RowClose A Z A' Z' (r s p))
    (hqP : ∀ s p, P (q s p)) (hrP : ∀ s p, P (r s p)) {g : (Fin t → ℝ) → ℝ} {B L : ℝ}
    (hB : ∀ x, |g x| ≤ B) (hL : ∀ x y, |g x - g y| ≤ L * ‖x - y‖) :
    RowClose A Z A' Z' fun u z => g fun s => ∑ p, q s p u z * r s p u z := by
  let e : Fin t × Fin N ≃ Fin (t * N) := finProdFinEquiv
  let g' : (Fin (t * N) → ℝ) → ℝ := fun x => g fun s => ∑ p, x (e (s, p))
  have hL' : ∀ x y, |g' x - g' y| ≤ (|L| * N) * ‖x - y‖ := fun x y => by
    refine (hL _ _).trans ?_
    have hn : ‖(fun s => ∑ p, x (e (s, p))) - fun s => ∑ p, y (e (s, p))‖ ≤ N * ‖x - y‖ := by
      refine (pi_norm_le_iff_of_nonneg (by positivity)).2 fun s => ?_
      rw [Pi.sub_apply, ← sum_sub_distrib, Real.norm_eq_abs]
      refine (abs_sum_le_sum_abs _ _).trans ?_
      calc ∑ p, |x (e (s, p)) - y (e (s, p))| ≤ ∑ _p : Fin N, ‖x - y‖ :=
            sum_le_sum fun p _ => by simpa using norm_le_pi_norm (x - y) (e (s, p))
        _ = N * ‖x - y‖ := by simp
    calc L * ‖(fun s => ∑ p, x (e (s, p))) - fun s => ∑ p, y (e (s, p))‖
        ≤ |L| * (N * ‖x - y‖) := mul_le_mul (le_abs_self L) hn (norm_nonneg _) (abs_nonneg L)
      _ = _ := by ring
  have hc := close_lip_bdd_mul (g := g')
    (X := fun c => rowVal A Z (q (e.symm c).1 (e.symm c).2)) (X' := fun c => rowVal A' Z' (q (e.symm c).1 (e.symm c).2))
    (Y := fun c => rowVal A Z (r (e.symm c).1 (e.symm c).2)) (Y' := fun c => rowVal A' Z' (r (e.symm c).1 (e.symm c).2))
    (fun c => hq _ _) (fun c => hr _ _) (fun c => h.msBdd (hqP _ _)) (fun c => h.msBdd (hrP _ _)) (fun x => hB _) hL'
  refine close_of_eq ?_ ?_ hc
  · funext n Ws i
    simp only [rowVal, g', e, Equiv.symm_apply_apply]
  · funext n Ws i
    simp only [rowVal, g', e, Equiv.symm_apply_apply]

end RowsLLN

/-- The LLN for rows survives overwriting entry E of the events by a constant. -/
lemma RowsLLN.update {K : ℕ} {U Zs : (Fin K → ℝ) → ℕ → ℝ} (h : RowsLLN GenPL A Z U Zs) (E : ℕ) (c : ℝ) :
    RowsLLN GenPL A (fun n Ws i => Function.update (Z n Ws i) E c) U (fun ξ => Function.update (Zs ξ) E c) :=
  ⟨fun q hq f _ _ hf => h.lln (fun d u z => q d u (Function.update z E c)) (fun d => (hq d).update E c) f hf,
    fun q hq => h.pb (fun u z => q u (Function.update z E c)) (hq.update E c)⟩

/-! ### The columns -/

variable (mat : ℕ → Fin M) (tr : ℕ → Bool)

/-- The rows of a program's G-vars at horizon K. -/
abbrev gRows (X : InMap) (K : ℕ) : Rows M := fun n Ws i => eg (gvarsT mat tr X n K Ws i)

/-- **Columns of two programs with the same row-functional inputs are close**: for two programs on the same matrices
    whose inputs are the same row functional φ_k of their rows and events (Z, Z'), if φ_k is close whenever the columns
    below k are, every column is close. -/
theorem rows_close {X X' : InMap} {K : ℕ} (φ : ℕ → RowFn)
    (hX : ∀ {n : ℕ} (Ws : Idx M n → ℝ) {k : ℕ}, k < K → ∀ j,
      xin X (gvarsT mat tr X n k Ws) k j = φ k (eg (gvarsT mat tr X n K Ws j)) (Z n Ws j))
    (hX' : ∀ {n : ℕ} (Ws : Idx M n → ℝ) {k : ℕ}, k < K → ∀ j,
      xin X' (gvarsT mat tr X' n k Ws) k j = φ k (eg (gvarsT mat tr X' n K Ws j)) (Z' n Ws j))
    (hφ : ∀ k < K, (∀ s < k, RowClose (gRows mat tr X K) Z (gRows mat tr X' K) Z' fun u _ => u s) →
      RowClose (gRows mat tr X K) Z (gRows mat tr X' K) Z' (φ k)) :
    ∀ s < K, RowClose (gRows mat tr X K) Z (gRows mat tr X' K) Z' fun u _ => u s := by
  have hcol : ∀ s (hs : s < K), RowClose (gRows mat tr X K) Z (gRows mat tr X' K) Z' (fun u _ => u s) ↔
      MsToZero fun n Ws i => gvarsT mat tr X n K Ws i ⟨s, hs⟩ - gvarsT mat tr X' n K Ws i ⟨s, hs⟩ := fun s hs => by
    simp only [RowClose, Close, rowVal, gRows, eg, hs, ↓reduceDIte]
  have h := gvars_msClose (opNormBound_holds M) mat tr (fun _ _ => X) (fun _ _ => X') K fun k hk hprev => by
    refine close_of_eq ?_ ?_ (hφ k hk fun s hs => (hcol s (by omega)).2 (hprev ⟨s, by omega⟩ hs))
    · funext n Ws j
      exact hX Ws hk j
    · funext n Ws j
      exact hX' Ws hk j
  exact fun s hs => (hcol s hs).2 (h ⟨s, hs⟩)

end TensorEngine.Programs.GenX
