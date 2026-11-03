/- NETSOR⊤+: the empirical moments do not change when later G-vars are appended (`momF_snoc`) or when the array
   is restricted (`momF_restrict`); the row-map inputs with the moments read from the parameters are the inputs of
   the program once the stored moments are the empirical ones (`inpM_eq_xin`, `empGramM_eq`); measurability of
   the input map (`meas_xM`). -/
import Mathlib.Probability.Moments.Basic
import TensorEngine.Proofs.Limits.PseudoLipschitz
import TensorEngine.Proofs.Programs.General.X.MDefs

open MeasureTheory ProbabilityTheory Finset

noncomputable section

namespace TensorEngine.Programs.GenX

open Limits (PseudoLipschitz)

variable {n : ℕ} (σ : ℕ → ℝ) (φ : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ)
  (ψ : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ)

lemma momF_eq {a : ℕ} (G : Fin n → Fin a → ℝ) (b : ℕ) :
    momF ψ G b = if h : b ≤ a then (∑ i, ψ b (fun c : Fin b => momF ψ G c) (fun c => G i (Fin.castLE h c))) / n
      else 0 := by
  rw [momF]

lemma momF_snoc {k : ℕ} (G : Fin n → Fin k → ℝ) (z : Fin n → ℝ) :
    ∀ b ≤ k, momF ψ (fun i => Fin.snoc (α := fun _ => ℝ) (G i) (z i)) b = momF ψ G b := by
  intro b
  induction b using Nat.strong_induction_on with
  | _ b ih =>
  intro hb
  rw [momF_eq, momF_eq, dif_pos (hb.trans (Nat.le_succ k)), dif_pos hb]
  congr 1
  refine sum_congr rfl fun i _ => ?_
  have h1 : (fun c : Fin b => momF ψ (fun i => Fin.snoc (α := fun _ => ℝ) (G i) (z i)) c)
      = fun c : Fin b => momF ψ G c := funext fun c => ih c c.isLt (c.isLt.le.trans hb)
  have h2 : (fun c : Fin b => (Fin.snoc (α := fun _ => ℝ) (G i) (z i) : Fin (k + 1) → ℝ)
      (Fin.castLE (hb.trans (Nat.le_succ k)) c)) = fun c => G i (Fin.castLE hb c) := by
    funext c
    have : (Fin.castLE (hb.trans (Nat.le_succ k)) c : Fin (k + 1)) = Fin.castSucc (Fin.castLE hb c) := rfl
    rw [this]
    exact Fin.snoc_castSucc (α := fun _ => ℝ) _ _ _
  rw [h1, h2]

lemma momF_restrict {k a : ℕ} (G : Fin n → Fin k → ℝ) (ha : a ≤ k) :
    ∀ b ≤ a, momF ψ (fun i (c : Fin a) => G i (Fin.castLE ha c)) b = momF ψ G b := by
  intro b
  induction b using Nat.strong_induction_on with
  | _ b ih =>
  intro hb
  rw [momF_eq, momF_eq, dif_pos hb, dif_pos (hb.trans ha)]
  congr 1
  refine sum_congr rfl fun i _ => ?_
  have h1 : (fun c : Fin b => momF ψ (fun i (c : Fin a) => G i (Fin.castLE ha c)) c)
      = fun c : Fin b => momF ψ G c := funext fun c => ih c c.isLt (c.isLt.le.trans hb)
  rw [h1]
  rfl

lemma xin_xM {k : ℕ} (G : Fin n → Fin k → ℝ) {a : ℕ} (ha : a ≤ k) (j : Fin n) :
    xin (xM σ φ ψ) G a j = σ a * φ a (fun b : Fin a => momF ψ G b) (fun c => G j (Fin.castLE ha c)) := by
  unfold xin
  rw [dif_pos ha]
  show σ a * φ a (fun b : Fin a => momF ψ (fun i (c : Fin a) => G i (Fin.castLE ha c)) b)
    (fun c => G j (Fin.castLE ha c)) = _
  congr 2
  funext b
  exact momF_restrict ψ G ha b b.isLt.le

lemma inpM_eq_xin {m k : ℕ} (θ : ParG m) (G : Fin n → Fin k → ℝ) (hm : ∀ b < k, pg θ 4 b b = momF ψ G b)
    (a : ℕ) (j : Fin n) : inpM σ φ θ k a (G j) = xin (xM σ φ ψ) G a j := by
  by_cases ha : a ≤ k
  · rw [xin_xM σ φ ψ G ha j]
    unfold inpM
    rw [dif_pos ha]
    congr 2
    funext b
    exact hm b (lt_of_lt_of_le b.isLt ha)
  · unfold inpM xin
    rw [dif_neg ha, dif_neg ha]
    rfl

lemma empGramM_eq {m k : ℕ} (θ : ParG m) (G : Fin n → Fin k → ℝ) (hm : ∀ b < k, pg θ 4 b b = momF ψ G b) :
    empGramM σ φ θ G = empGram (xM σ φ ψ) G := by
  funext a b
  unfold empGramM empGram ip
  simp_rw [inpM_eq_xin σ φ ψ θ G hm]

/-- Joint pseudo-Lipschitz regularity of a function of (moments, row) ∈ ℝ^a × ℝ^a. -/
def JointPL (f : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ) : Prop :=
  ∀ a, ∃ (L : ℝ) (p : ℕ), PseudoLipschitz (fun v : Fin (a + a) → ℝ =>
    f a (fun b => v (Fin.castAdd a b)) (fun c => v (Fin.natAdd a c))) L p

lemma jointPL_apply {f : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ} (a : ℕ) (m u : Fin a → ℝ) :
    f a m u = (fun v : Fin (a + a) → ℝ => f a (fun b => v (Fin.castAdd a b)) (fun c => v (Fin.natAdd a c)))
      (Fin.append m u) := by
  simp only [Fin.append_left, Fin.append_right]

lemma measurable_of_jointPL {f : (k : ℕ) → (Fin k → ℝ) → (Fin k → ℝ) → ℝ} (hf : JointPL f) (a : ℕ) :
    Measurable fun p : (Fin a → ℝ) × (Fin a → ℝ) => f a p.1 p.2 := by
  obtain ⟨L, p, h⟩ := hf a
  have happ : Continuous fun p : (Fin a → ℝ) × (Fin a → ℝ) => (Fin.append p.1 p.2 : Fin (a + a) → ℝ) := by
    refine continuous_pi fun i => ?_
    refine Fin.addCases (fun b => ?_) (fun c => ?_) i
    · simp only [Fin.append_left]
      exact (continuous_apply b).comp continuous_fst
    · simp only [Fin.append_right]
      exact (continuous_apply c).comp continuous_snd
  have e : (fun q : (Fin a → ℝ) × (Fin a → ℝ) => f a q.1 q.2)
      = (fun v : Fin (a + a) → ℝ => f a (fun b => v (Fin.castAdd a b)) (fun c => v (Fin.natAdd a c)))
        ∘ (fun q : (Fin a → ℝ) × (Fin a → ℝ) => (Fin.append q.1 q.2 : Fin (a + a) → ℝ)) :=
    funext fun q => jointPL_apply a q.1 q.2
  rw [e]
  exact (h.continuous.comp happ).measurable

variable {ψ}

lemma measurable_momF_of_meas (hψ : ∀ a, Measurable fun p : (Fin a → ℝ) × (Fin a → ℝ) => ψ a p.1 p.2)
    {a : ℕ} : ∀ b, Measurable fun G : Fin n → Fin a → ℝ => momF ψ G b := by
  intro b
  induction b using Nat.strong_induction_on with
  | _ b ih =>
  have e : (fun G : Fin n → Fin a → ℝ => momF ψ G b) = fun G => if h : b ≤ a then
      (∑ i, ψ b (fun c : Fin b => momF ψ G c) (fun c => G i (Fin.castLE h c))) / n else 0 := by
    funext G
    rw [momF_eq]
  rw [e]
  by_cases h : b ≤ a
  · simp only [dif_pos h]
    refine (Finset.measurable_sum _ fun i _ => ?_).div_const _
    have hm : Measurable fun G : Fin n → Fin a → ℝ => (fun c : Fin b => momF ψ G c) :=
      measurable_pi_iff.2 fun c => ih c c.isLt
    have hr : Measurable fun G : Fin n → Fin a → ℝ => (fun c : Fin b => G i (Fin.castLE h c)) :=
      measurable_pi_iff.2 fun c => (measurable_pi_apply _).comp (measurable_pi_apply i)
    exact (hψ b).comp (hm.prodMk hr)
  · simp only [dif_neg h]
    exact measurable_const

lemma measurable_momF (hψ : JointPL ψ) {a : ℕ} : ∀ b, Measurable fun G : Fin n → Fin a → ℝ => momF ψ G b :=
  measurable_momF_of_meas (measurable_of_jointPL hψ)

variable {φ}

lemma meas_xM_of_meas (hφ : ∀ a, Measurable fun p : (Fin a → ℝ) × (Fin a → ℝ) => φ a p.1 p.2)
    (hψ : ∀ a, Measurable fun p : (Fin a → ℝ) × (Fin a → ℝ) => ψ a p.1 p.2) : Meas (xM σ φ ψ) := by
  intro n a
  rw [measurable_pi_iff]
  intro j
  have hm : Measurable fun G : Fin n → Fin a → ℝ => (fun b : Fin a => momF ψ G b) :=
    measurable_pi_iff.2 fun b => measurable_momF_of_meas hψ b
  exact measurable_const.mul ((hφ a).comp (hm.prodMk (measurable_pi_apply j)))

lemma meas_xM (hφ : JointPL φ) (hψ : JointPL ψ) : Meas (xM σ φ ψ) :=
  meas_xM_of_meas σ (measurable_of_jointPL hφ) (measurable_of_jointPL hψ)

end TensorEngine.Programs.GenX
