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

/-- Iterate the two closure rules on the executed prefix [TP4b:eqn:apriori_moment_control]. -/
theorem regular_prefix {M d : ℕ} (P : ScalarProgram M d) (K : ℕ) (hs : SmoothPrefix P K)
    (m : ℕ → ℝ) (j : Fin (K + K)) :
    RowRegular m (fun n i c W => P.rows K c n W i j) := by
  sorry

/-- A smooth empirical scalar and n times each nonempty first scaled partial have tame jets [TP4b:lemma:dc_bound]. -/
theorem readout_partials {M d K : ℕ} (P : ScalarProgram M d) (hs : SmoothPrefix P K)
    {f : (Fin (K + K) → ℝ) → ℝ} (hf : PolySmooth f) (m : ℕ → ℝ) :
    ParamTame m (fun n (_ : Unit) c W => P.avg f c n W) ∧
    ParamTame m (fun n (e : Idx M n) c W => (n : ℝ) * dir e (P.avg f c n) W) := by
  sorry

end TensorEngine.Programs.OuterNG
