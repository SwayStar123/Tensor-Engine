/- Heterogeneous row inputs and moments for the existing exact square resampling engine.
   Width-dependent coefficients are allowed. This file proves no asymptotic master theorem. -/
import TensorEngine.Proofs.Programs.General.X.LawG
import TensorEngine.Proofs.Programs.General.X.MMom

open MeasureTheory ProbabilityTheory Finset

noncomputable section

namespace TensorEngine.Programs.FiniteTypes

open GenX

/-- A scalar function of the previous moments and the row history. -/
abbrev RowFunction := (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ

variable {T : Type*} {n : ℕ}

/-- Empirical moments when the row function is selected by its deterministic type. -/
def moments (lab : Fin n → T) (ψ : T → RowFunction) {a : ℕ}
    (G : Fin n → Fin a → ℝ) (b : ℕ) : ℝ :=
  if h : b ≤ a then
    (∑ i, ψ (lab i) b (fun c : Fin b => moments lab ψ G c)
      (fun c => G i (Fin.castLE h c))) / n
  else 0
termination_by b
decreasing_by exact c.isLt

/-- The existing general evaluator can execute row-type-dependent functions and coefficients. -/
def inputMap (lab : ∀ n, Fin n → T) (scale : ℕ → ℕ → ℝ)
    (φ ψ : ℕ → T → RowFunction) : GenX.InMap :=
  fun {n} a G j => scale n a * φ n (lab n j) a (fun b : Fin a => moments (lab n) (ψ n) G b) (G j)

lemma moments_eq (lab : Fin n → T) (ψ : T → RowFunction) {a : ℕ}
    (G : Fin n → Fin a → ℝ) (b : ℕ) :
    moments lab ψ G b = if h : b ≤ a then
      (∑ i, ψ (lab i) b (fun c : Fin b => moments lab ψ G c)
        (fun c => G i (Fin.castLE h c))) / n else 0 := by rw [moments]

/-- Appending a later G-variable leaves the earlier typed moments unchanged. -/
lemma moments_snoc (lab : Fin n → T) (ψ : T → RowFunction) {k : ℕ}
    (G : Fin n → Fin k → ℝ) (z : Fin n → ℝ) :
    ∀ b ≤ k, moments lab ψ (fun i => Fin.snoc (α := fun _ => ℝ) (G i) (z i)) b = moments lab ψ G b := by
  intro b
  induction b using Nat.strong_induction_on with
  | _ b ih =>
    intro hb
    rw [moments_eq, moments_eq, dite_eq_left (hb.trans (Nat.le_succ k)), dite_eq_left hb]
    congr 1
    apply sum_congr rfl
    intro i _
    have hm : (fun c : Fin b => moments lab ψ (fun i => Fin.snoc (α := fun _ => ℝ) (G i) (z i)) c) =
        fun c : Fin b => moments lab ψ G c := funext fun c => ih c c.isLt (c.isLt.le.trans hb)
    rw [hm]
    congr 1
    funext c
    exact Fin.snoc_castSucc (α := fun _ => ℝ) _ _ (Fin.castLE hb c)

lemma moments_restrict (lab : Fin n → T) (ψ : T → RowFunction) {k a : ℕ}
    (G : Fin n → Fin k → ℝ) (ha : a ≤ k) :
    ∀ b ≤ a, moments lab ψ (fun i (c : Fin a) => G i (Fin.castLE ha c)) b = moments lab ψ G b := by
  intro b
  induction b using Nat.strong_induction_on with
  | _ b ih =>
    intro hb
    rw [moments_eq, moments_eq, dite_eq_left hb, dite_eq_left (hb.trans ha)]
    congr 1
    apply sum_congr rfl
    intro i _
    have hm : (fun c : Fin b => moments lab ψ (fun i (c : Fin a) => G i (Fin.castLE ha c)) c) =
        fun c : Fin b => moments lab ψ G c := funext fun c => ih c c.isLt (c.isLt.le.trans hb)
    rw [hm]
    rfl

variable (lab : ∀ n, Fin n → T) (scale : ℕ → ℕ → ℝ) (φ ψ : ℕ → T → RowFunction)

lemma xin_inputMap {k : ℕ} (G : Fin n → Fin k → ℝ) {a : ℕ} (ha : a ≤ k) (j : Fin n) :
    GenX.xin (inputMap lab scale φ ψ) G a j =
      scale n a * φ n (lab n j) a (fun b : Fin a => moments (lab n) (ψ n) G b)
        (fun c => G j (Fin.castLE ha c)) := by
  unfold GenX.xin
  rw [dite_eq_left ha]
  change scale n a * φ n (lab n j) a
    (fun b : Fin a => moments (lab n) (ψ n) (fun i (c : Fin a) => G i (Fin.castLE ha c)) b) _ = _
  congr 2
  funext b
  exact moments_restrict (lab n) (ψ n) G ha b b.isLt.le

/-- The existing row-input formula remains valid, with the nonlinearity selected by row type.
    All types use the same stored empirical moments. -/
lemma inpM_eq_xin {m k : ℕ} (θ : GenX.ParG m) (G : Fin n → Fin k → ℝ)
    (hm : ∀ b < k, GenX.pg θ 4 b b = moments (lab n) (ψ n) G b) (a : ℕ) (j : Fin n) :
    GenX.inpM (scale n) (φ n (lab n j)) θ k a (G j) =
      GenX.xin (inputMap lab scale φ ψ) G a j := by
  by_cases ha : a ≤ k
  · rw [xin_inputMap lab scale φ ψ G ha j]
    unfold GenX.inpM
    rw [dite_eq_left ha]
    congr 2
    funext b
    exact hm b (lt_of_lt_of_le b.isLt ha)
  · unfold GenX.inpM GenX.xin
    rw [dite_eq_right ha, dite_eq_right ha]
    rfl

/-- The type-dependent row inputs compute the actual empirical Gram matrix of the execution. -/
lemma empGram_eq {m k : ℕ} (θ : GenX.ParG m) (G : Fin n → Fin k → ℝ)
    (hm : ∀ b < k, GenX.pg θ 4 b b = moments (lab n) (ψ n) G b) (a b : ℕ) :
    (∑ i, GenX.inpM (scale n) (φ n (lab n i)) θ k a (G i) *
      GenX.inpM (scale n) (φ n (lab n i)) θ k b (G i)) / n =
        GenX.empGram (inputMap lab scale φ ψ) G a b := by
  unfold GenX.empGram ip
  simp_rw [inpM_eq_xin lab scale φ ψ θ G hm]

lemma measurable_moments (hψ : ∀ n t, JointPL (ψ n t)) {a : ℕ} :
    ∀ b, Measurable (fun G : Fin n → Fin a → ℝ => moments (lab n) (ψ n) G b) := by
  intro b
  induction b using Nat.strong_induction_on with
  | _ b ih =>
    have he : (fun G : Fin n → Fin a → ℝ => moments (lab n) (ψ n) G b) =
        fun G => if h : b ≤ a then
          (∑ i, ψ n (lab n i) b (fun c : Fin b => moments (lab n) (ψ n) G c)
            (fun c => G i (Fin.castLE h c))) / n else 0 := funext fun G => moments_eq _ _ G b
    rw [he]
    split_ifs with hb
    · apply Measurable.div_const
      apply Finset.measurable_sum
      intro i _
      exact (measurable_of_jointPL (hψ n (lab n i)) b).comp
        ((measurable_pi_iff.2 fun (c : Fin b) => ih c c.isLt).prodMk
          (measurable_pi_iff.2 fun c => (measurable_pi_apply _).comp (measurable_pi_apply i)))
    · exact measurable_const

lemma measurable_inputMap (hφ : ∀ n t, JointPL (φ n t)) (hψ : ∀ n t, JointPL (ψ n t)) :
    GenX.Meas (inputMap lab scale φ ψ) := by
  intro n a
  apply measurable_pi_iff.2
  intro j
  exact ((measurable_of_jointPL (hφ n (lab n j)) a).comp
    ((measurable_pi_iff.2 fun (b : Fin a) => measurable_moments lab ψ hψ b).prodMk
      (measurable_pi_apply j))).const_mul _

/-- Exact resampling for the heterogeneous square execution, at every width and with arbitrary reuse.
    A separate finite encoding is needed to identify a particular rectangular evaluator with this execution. -/
theorem resample_law {M : ℕ} (mat : ℕ → Fin M) (tr : ℕ → Bool)
    (hφ : ∀ n t, JointPL (φ n t)) (hψ : ∀ n t, JointPL (ψ n t)) (n K : ℕ) :
    (matsLaw M n).map (GenX.gvarsT mat tr (inputMap lab scale φ ψ) n K) =
      (Limits.weightLaw n K).map (GenX.resGen mat tr (inputMap lab scale φ ψ) K) :=
  GenX.resampleGen_law mat tr _ (measurable_inputMap lab scale φ ψ hφ hψ) K

/- The next required finite identity is a heterogeneous version of `GenX.rowInv_succ`:

     rowInv_succ_types {K k} (hk : k < K) (E : Fin n → Fin (k+1) → ℝ)
       (ih : RowInvTypes lab scale φ ψ mat tr K k (initCol E)) :
       RowInvTypes lab scale φ ψ mat tr K (k+1) E.

   Here `zTyped n t k θ ξ := GenX.zG mat tr (scale n) (φ n t) k θ ξ`; one shared
   `thetaHatTyped` is built with the existing `GenX.growP`, using type-selected row maps
   inside every average and `ψ n (lab n i)` in moment slot 4. `RowInvTypes` must assert
   (1) resGen = zTyped at lab n i, (2) direction = gsDir, (3) answer = aRow or zero,
   (4) stored diagonal = empirical pivot, (5) inverse-pivot slot, (6) correction slot,
   and (7) stored moments = `moments`. Existing `GenX.rowInv_succ` cannot instantiate:
   its common `xM`, `momF`, and `thetaHatG` apply one φ/ψ to every row.

   For disjoint CDC blocks, lab n selects the class, φ is zero off the instruction's
   input class, and histories zero the coordinates of other output classes. The scale
   is σ_k * sqrt(N / n_source(w)), with the ORIGINAL source of matrix w even for Wᵀ.
   A class moment uses ψ times N / n_class on its class and zero elsewhere. These
   width-dependent functions fit `inputMap`; their finite rectangular encoding and
   the subsequent parameter convergence/rank proofs are not established here. -/

#print axioms inpM_eq_xin
#print axioms empGram_eq
#print axioms resample_law

end TensorEngine.Programs.FiniteTypes
