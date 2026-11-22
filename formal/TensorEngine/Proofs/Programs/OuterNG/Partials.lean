import TensorEngine.Proofs.Programs.OuterAS.Copy
import TensorEngine.Proofs.Programs.OuterNG.Setup
import TensorEngine.Proofs.Programs.Univ.Apriori.Newcoord

open MeasureTheory
open scoped ContDiff

noncomputable section

namespace TensorEngine.Programs.OuterNG

open OuterAS Univ

abbrev ScalarFamily (M d : ℕ) (ι : ℕ → Type) :=
  (n : ℕ) → ι n → (Fin d → ℝ) → (Idx M n → ℝ) → ℝ

/-- Differentiate deterministic scalar arguments, leaving the primitive draw fixed. -/
def scalarPartial {d : ℕ} : List (Fin d) → ((Fin d → ℝ) → ℝ) → (Fin d → ℝ) → ℝ
  | [], f => f
  | a :: l, f => scalarPartial l (pdv f a)

/-- Univ.Tame with polynomial bounds in the external parameters, including their mixed partials. -/
structure ParamTame {M d : ℕ} {ι : ℕ → Type} (m : ℕ → ℝ) (F : ScalarFamily M d ι) : Prop where
  smooth : ∀ n i, ContDiff ℝ ∞ (fun z : (Fin d → ℝ) × (Idx M n → ℝ) => F n i z.1 z.2)
  moments : ∀ (l : List (Fin d)) (R q : ℕ), ∃ (C : ℝ) (D : ℕ), ∀ n i c (ν : Idx M n → Measure ℝ),
    (∀ e, InClass m (ν e)) → ∀ es : List (Idx M n), es.length ≤ R →
      MomLe (prodLaw ν) (spd es (fun W => scalarPartial l (fun u => F n i u W) c)) q
        (C * (1 + ‖c‖) ^ D)

/-- A finite smooth composition keeps the same parameter field and primitive matrices. -/
theorem paramTame_comp {M d j : ℕ} {ι : ℕ → Type} {m : ℕ → ℝ} {f : (Fin j → ℝ) → ℝ}
    (hf : PolySmooth f) (F : Fin j → ScalarFamily M d ι) (h : ∀ a, ParamTame m (F a)) :
    ParamTame m (fun n i c W => f (fun a => F a n i c W)) := by
  sorry

/-- The cardinality in the normalized sum cancels before taking the uniform moment bound. -/
theorem paramTame_average {M d : ℕ} {ι β : ℕ → Type} [∀ n, Fintype (β n)] {m : ℕ → ℝ}
    (F : ScalarFamily M d (fun n => ι n × β n)) (h : ParamTame m F) :
    ParamTame m (fun n i c W => (∑ t, F n (i, t) c W) / Fintype.card (β n)) := by
  sorry

/-- The injective entry count in Univ.newcoord_tame works for any tame input row. -/
theorem paramTame_matvec {M d : ℕ} {m : ℕ → ℝ} (w : Fin M) (tr : Bool)
    (F : ScalarFamily M d Fin) (h : ParamTame m F) :
    ParamTame m (fun n i c W => (∑ j, (if tr then W (w, j, i) else W (w, i, j)) *
      F n j c W) / Real.sqrt n) := by
  sorry

/-- An arbitrary tame cotangent absorbs the transpose Jacobian without a width factor. -/
structure RowRegular {M d : ℕ} (m : ℕ → ℝ) (F : ScalarFamily M d Fin) : Prop where
  values : ParamTame m F
  pull : ∀ A : ScalarFamily M d Fin, ParamTame m A →
    ParamTame m (fun n (e : Idx M n) c W => ∑ i, A n i c W * dir e (F n i c) W)

/-- Backpropagating a MatMul uses its opposite orientation and one direct entry term. -/
theorem regular_matvec {M d : ℕ} {m : ℕ → ℝ} (w : Fin M) (tr : Bool) (s : ℝ)
    (F : ScalarFamily M d Fin) (h : RowRegular m F) :
    RowRegular m (fun n i c W => s * (∑ j, (if tr then W (w, j, i) else W (w, i, j)) *
      F n j c W) / Real.sqrt n) := by
  sorry

/-- Fixing any differentiated slot leaves exactly r free indices [TP4b:eqn:outernonlin]. -/
theorem regular_outer {M d k : ℕ} {m : ℕ → ℝ} (P : ScalarKernels d)
    (hs : PolySmooth (flatKernel P k)) (F : Fin (k + k) → ScalarFamily M d Fin)
    (h : ∀ j, RowRegular m (F j)) :
    RowRegular m (fun n i c W => (∑ β : Fin (P.order k) → Fin n,
      P.kernel c k (fun j => F j n i c W) (fun t j => F j n (β t) c W)) / (n : ℝ) ^ P.order k) := by
  sorry

/-- The encoded rows have uniform jets for each fixed smooth prefix [TP4b:5460-5475]. -/
theorem regular_prefix {M d : ℕ} (P : ScalarProgram M d) (K : ℕ) (hs : SmoothPrefix P K)
    (m : ℕ → ℝ) (j : Fin (K + K)) :
    RowRegular m (fun n i c W => P.rows K c n W i j) := by
  sorry

/-- Holding the external scalars fixed, every nonempty scaled entry derivative gains 1/n [TP4b:5484-5495]. -/
theorem readout_partials {M d K : ℕ} (P : ScalarProgram M d) (hs : SmoothPrefix P K)
    {f : (Fin (K + K) → ℝ) → ℝ} (hf : PolySmooth f) (m : ℕ → ℝ) :
    ParamTame m (fun n (_ : Unit) c W => P.avg f c n W) ∧
    ParamTame m (fun n (e : Idx M n) c W => (n : ℝ) * dir e (P.avg f c n) W) := by
  let row : Fin (K + K) → ScalarFamily M d Fin := fun j n i c W => P.rows K c n W i j
  have hrow (j : Fin (K + K)) : RowRegular m (row j) := regular_prefix P K hs m j
  let test : ScalarFamily M d Fin := fun n i c W => f (fun j => row j n i c W)
  have htest : ParamTame m test := paramTame_comp hf row (fun j => (hrow j).values)
  constructor
  · let terms : ScalarFamily M d (fun n => Unit × Fin n) := fun n i => test n i.2
    have hterms : ParamTame m terms := by
      refine ⟨fun n i => htest.smooth n i.2, ?_⟩
      intro l R q
      obtain ⟨C, D, hC⟩ := htest.moments l R q
      exact ⟨C, D, fun n i => hC n i.2⟩
    simpa only [terms, test, row, ScalarProgram.avg, Fintype.card_fin] using
      paramTame_average (ι := fun _ => Unit) (β := Fin) terms hterms
  · let cotangent (j : Fin (K + K)) : ScalarFamily M d Fin :=
      fun n i c W => pdv f j (fun a => row a n i c W)
    have hcotangent (j : Fin (K + K)) : ParamTame m (cotangent j) :=
      paramTame_comp (hf.pdv j) row (fun a => (hrow a).values)
    let pullback (j : Fin (K + K)) : ScalarFamily M d (Idx M) :=
      fun n e c W => ∑ i, cotangent j n i c W * dir e (row j n i c) W
    have hpullback (j : Fin (K + K)) : ParamTame m (pullback j) :=
      (hrow j).pull (cotangent j) (hcotangent j)
    have hsum : PolySmooth (fun v : Fin (K + K) → ℝ => ∑ j, v j) :=
      PolySmooth.sum Finset.univ (fun j _ => polySmooth_coord j)
    have hscaled : (fun n (e : Idx M n) c W => (n : ℝ) * dir e (P.avg f c n) W) =
        (fun n e c W => ∑ j, pullback j n e c W) := by
      funext n e c W
      have hn : (0 : ℝ) < n := Nat.cast_pos.2 (Nat.zero_lt_of_lt e.2.1.isLt)
      have hfix : ContDiff ℝ ∞ (fun B : Idx M n → ℝ => (c, B)) :=
        contDiff_const.prodMk contDiff_id
      have hrow_fixed (i : Fin n) (j : Fin (K + K)) : ContDiff ℝ ∞ (row j n i c) :=
        ((hrow j).values.smooth n i).comp hfix
      have htest_fixed (i : Fin n) : ContDiff ℝ ∞ (test n i c) :=
        (htest.smooth n i).comp hfix
      have havg : P.avg f c n = fun B => (n : ℝ)⁻¹ * ∑ i, test n i c B := by
        funext B
        simp only [ScalarProgram.avg, test, row, div_eq_inv_mul]
      calc
        (n : ℝ) * dir e (P.avg f c n) W = ∑ i, dir e (test n i c) W := by
          rw [havg, dir_const_mul _ (ContDiff.sum fun i _ => htest_fixed i) e,
            dir_sum _ (fun i _ => htest_fixed i) e, ← mul_assoc, mul_inv_cancel₀ hn.ne', one_mul]
        _ = ∑ i, ∑ j, cotangent j n i c W * dir e (row j n i c) W := by
          refine Finset.sum_congr rfl (fun i _ => ?_)
          exact congrFun (dir_comp hf.1 (hrow_fixed i) e) W
        _ = ∑ j, pullback j n e c W := Finset.sum_comm
    rw [hscaled]
    exact paramTame_comp hsum pullback hpullback

/-- Broadcast and average one normalized matrix entry supplied as the initial scalar. -/
def copiedEntry {n : ℕ} (e : Idx 1 n) (B : Idx 1 n → ℝ) : ℝ :=
  (copyProgram 1 0 (0 : Fin 1)).avg (K := 1) copyTest
    (fun _ => (Real.sqrt n)⁻¹ * B e) ((fun _ => Fin.elim0), B)

-- [TP4b:5486,5490] "and any scalar $c$ of the program," and "\EV \left|\partial^\PP c \right|^p = O(n^{-p})".
-- The sign input is ±1/√n, hence tends to zero on every sign path with all moments bounded.
/-- Differentiating through the supplied input gives first absolute derivative moment one. -/
theorem copied_entry_partial {n : ℕ} (hn : 0 < n) (e : Idx 1 n) :
    dir e (copiedEntry e) = (fun _ => 1) ∧
      (∫ B, |dir e (copiedEntry e) B| ∂prodLaw ((rademacherEntries 1).law n)) = 1 := by
  have hcopy : copiedEntry e = (fun B => (Real.sqrt n)⁻¹ * B e) := by
    funext B
    exact (copy_values 1 0 (0 : Fin 1) _).1 n hn _
  have hdir : dir e (copiedEntry e) = fun _ => 1 := by
    rw [hcopy, dir_const_mul _ (contDiff_apply ℝ ℝ e), dir_coord]
    simp [(Real.sqrt_pos.2 (Nat.cast_pos.2 hn)).ne']
  refine ⟨hdir, ?_⟩
  rw [hdir]
  change (∫ _ : Idx 1 n → ℝ, |(1 : ℝ)| ∂iidLaw rademacher 1 n) = 1
  simp

end TensorEngine.Programs.OuterNG
