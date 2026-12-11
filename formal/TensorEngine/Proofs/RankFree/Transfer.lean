import TensorEngine.Proofs.RankFree.Continuity
import TensorEngine.Proofs.RankFree.Answers
import TensorEngine.Proofs.Programs.Measurable.RankStability
import TensorEngine.Proofs.Programs.Stability.OpNorm

open MeasureTheory Finset
open scoped ENNReal Classical

noncomputable section

namespace TensorEngine.Programs.RankFree

open StableDeg (mom)

/-- The two square modes of the reduction lemma. -/
inductive Mode
  | fast
  | probability

/-- Error-tail ideal selected by the mode. -/
def Mode.rate : Mode → RatePred
  | .fast => Rate.FastRate
  | .probability => Rate.ProbRate

/-- Fixed-ceiling fast tails, or ordinary boundedness in probability. -/
def Mode.bdd {M : ℕ} (mode : Mode) (Y : ∀ n, Draw M n → ℝ) : Prop :=
  match mode with
  | .fast => ∃ B : ℝ, Rate.FastRate fun n => matsLaw M n {W | B < Y n W}
  | .probability => Stab.BddInProb Y

/-- A row projected onto S (zero in its complementary coordinates). -/
def mask {k : ℕ} (S : Set ℕ) (u : Row k) : Row k :=
  fun j => if (j : ℕ) ∈ S then u j else 0

/-- T2.3 growth relative to S, with a strictly subcritical mixed exponent. -/
def MixedGrowth {k l : ℕ} (S : Set ℕ) (q : ℕ) (f : Kernel k l) (θ : Row l) : Prop :=
  ∃ ρ > 0, ∃ A ≥ 0, ∃ p₁ p₂ : ℕ, ∃ α : ℝ, 0 ≤ α ∧ α < 2 / (q : ℝ) ∧
    ∀ u a, ‖a - θ‖ ≤ ρ →
      |f (u, a)| ≤ A * ((1 + ‖mask S u‖) ^ p₁ +
        (1 + ‖mask S u‖) ^ p₂ * (1 + ‖mask Sᶜ u‖) ^ α +
        (1 + ‖mask Sᶜ u‖) ^ (2 / (q : ℝ)))

/-- The growth and oscillation clauses of (S,q)-admissibility. -/
def Admissible {k l : ℕ} (S : Set ℕ) (q : ℕ) (f : Kernel k l)
    (μ : Measure (Row k)) (θ : Row l) : Prop :=
  Measurable f ∧ MixedGrowth S q f θ ∧ ∃ p, Oscillation p f μ θ

variable {M K L : ℕ} (P : Program M K L)

/-- Even coordinate moments of the executed G-vars in S at a prefix. -/
def Program.momBdd (mode : Mode) (S : Set ℕ) (k : ℕ) : Prop :=
  match mode with
  | .fast => ∀ t < k, t ∈ S → ∀ r > 0, Mode.fast.bdd fun n W => mom (2 * r) (GenX.colOf (P.rows k n W) t)
  | .probability => NoRank.MomBdd (fun n W i => mask S (P.rows k n W i))

/-- Moments of the opposite-class sum, without termwise flatness. -/
def Program.zdotSumMom (mode : Mode) : Prop :=
  ∀ k < K, ∀ r > 0, mode.bdd fun n W =>
    mom (2 * r) (∑ t ∈ range k, if cls P.mat P.tr t = oppClass P.mat P.tr k then
      NoRank.zdot P.mat P.tr P.input n K W k t else 0)

/-- Prefix invariant: coupled rows, scalars, and selected higher moments. -/
def Program.prefix (mode : Mode) (S : Set ℕ) (k : ℕ) : Prop :=
  P.frozenCv mode.rate k ∧ P.scalarCv mode.rate k ∧ P.momBdd mode S k

/-- Admissibility of every matrix input and scalar instruction. -/
structure Program.Mixed (S : Set ℕ) : Prop where
  gate : ∀ k < K, Admissible S 2 (P.φ k) (P.law k) (fun l => P.star k l)
  scalar : ∀ l < L, match P.scalar l with
    | .inl f => Admissible S 1 f (P.law (P.stage l)) (fun a => P.star (P.stage l) a)
    | .inr f => Measurable f ∧ ContinuousAt f (fun a => P.star (P.stage l) a)

lemma frozen_poly (S : Set ℕ) (h : P.Mixed S) (k : ℕ) :
    Measurable (P.frozen K k) ∧ Measurable.PolyBounded (P.frozen K k) := by
  sorry

/-- The frozen master and zero-stability estimates needed by the good/bad row split. -/
structure Program.FrozenStats (k : ℕ) : Prop where
  moments : Measurable.PolyMoments (P.law k)
  average : ∀ f : Row k → ℝ, Measurable f → Measurable.PolyBounded f →
    Conv Rate.FastRate (fun n W => avg fun i => f (P.frozenRows k n W i)) (∫ u, f u ∂P.law k)
  nullRows : ∀ B : Set (Row k), MeasurableSet B → P.law k B = 0 →
    Rate.FastRate fun n => matsLaw M n {W | ∃ i, P.frozenRows k n W i ∈ B}

lemma frozen_stats {k : ℕ} (hk : k ≤ K)
    (hpoly : ∀ a, Measurable (P.frozen K a) ∧ Measurable.PolyBounded (P.frozen K a)) :
    P.FrozenStats k := by
  sorry

lemma mixed_transfer (mode : Mode) (S : Set ℕ) {k q d : ℕ} (hk : k ≤ K) (hq : q = 1 ∨ q = 2)
    (hstats : P.FrozenStats k)
    (hrow : P.frozenCv mode.rate k) (hmom : P.momBdd mode S k)
    (θ : ∀ n, Draw M n → Row d) (θ₀ : Row d)
    (hθ : ∀ j, Conv mode.rate (fun n W => θ n W j) (θ₀ j))
    (f : Kernel k d) (hf : Admissible S q f (P.law k) θ₀) :
    Conv mode.rate (fun n W => avg fun i =>
      |f (P.rows k n W i, θ n W) - f (P.frozenRows k n W i, θ₀)| ^ q) 0 := by
  sorry

lemma transfer_readout (mode : Mode) (S : Set ℕ) {k : ℕ} (hk : k ≤ K)
    (hstats : P.FrozenStats k)
    (f : Kernel k (count L P.stage k)) (hf : Admissible S 1 f (P.law k) (fun l => P.star k l))
    (hclose : Conv mode.rate (fun n W => avg fun i =>
      |f (P.rows k n W i, fun l => P.emp (P.rows k n W) l) -
        f (P.frozenRows k n W i, fun l => P.star k l)|) 0) :
    P.testCv mode.rate k f := by
  sorry

lemma prefix_zero (mode : Mode) (S : Set ℕ) : P.prefix mode S 0 := by
  sorry

lemma fast_op_norm_three :
    Rate.FastRate fun n => matsLaw M n {W | ∃ m : Fin M,
      ¬ Stab.OpNormLe (fun i j => W (m, i, j) / √(n : ℝ)) 3} := by
  sorry

lemma propagate_row (mode : Mode) (S : Set ℕ) {k : ℕ} (hk : k < K)
    (hnorm : Rate.FastRate fun n => matsLaw M n {W | ∃ m : Fin M,
      ¬ Stab.OpNormLe (fun i j => W (m, i, j) / √(n : ℝ)) 3})
    (h : P.Mixed S) (hp : P.prefix mode S k)
    (hclose : Conv mode.rate (fun n W => avg fun i =>
      |P.φ k (P.rows k n W i, fun l => P.emp (P.rows k n W) l) -
        P.φ k (P.frozenRows k n W i, fun l => P.star k l)| ^ 2) 0) :
    P.frozenCv mode.rate (k + 1) ∧ mode.bdd (fun n W => Stab.ms (GenX.xin P.input (P.rows k n W) k)) := by
  sorry

lemma propagate_scalars (mode : Mode) (S : Set ℕ) {k : ℕ} (hk : k < K)
    (h : P.Mixed S) (hp : P.prefix mode S k) (hg : P.frozenCv mode.rate (k + 1))
    (hm : P.momBdd mode S (k + 1))
    (htransfer : ∀ d (θ : ∀ n, Draw M n → Row d) θ₀,
      (∀ j, Conv mode.rate (fun n W => θ n W j) (θ₀ j)) →
      ∀ f, Admissible S 1 f (P.law (k + 1)) θ₀ →
        Conv mode.rate (fun n W => avg fun i =>
          |f (P.rows (k + 1) n W i, θ n W) - f (P.frozenRows (k + 1) n W i, θ₀)|) 0) :
    P.scalarCv mode.rate (k + 1) := by
  sorry

/-- Single shared prefix recursion: applications supply just the new column's moment argument. -/
theorem transfer_prefix (mode : Mode) (S : Set ℕ) (h : P.Mixed S)
    (hstep : ∀ k < K, P.prefix mode S k → P.frozenCv mode.rate (k + 1) →
      mode.bdd (fun n W => Stab.ms (GenX.xin P.input (P.rows k n W) k)) →
        P.momBdd mode S (k + 1)) :
    P.prefix mode S K := by
  have hpoly := frozen_poly P S h
  have go : ∀ k ≤ K, P.prefix mode S k := by
    intro k
    induction k with
    | zero => exact fun _ => prefix_zero P mode S
    | succ k ih =>
      intro hk
      have hlt : k < K := hk
      have hp := ih (Nat.le_of_lt hlt)
      have hclose := mixed_transfer P mode S (Nat.le_of_lt hlt) (Or.inr rfl) (frozen_stats P hlt.le hpoly) hp.1 hp.2.2
        (fun n W l => P.emp (P.rows k n W) l) (fun l => P.star k l)
        (fun l => hp.2.1 l l.isLt) (P.φ k) (h.gate k hlt)
      obtain ⟨hg, hx⟩ := propagate_row P mode S hlt fast_op_norm_three h hp hclose
      have hm := hstep k hlt hp hg hx
      refine ⟨hg, propagate_scalars P mode S hlt h hp hg hm ?_, hm⟩
      intro d θ θ₀ hθ f hf
      simpa only [pow_one] using
        mixed_transfer P mode S hk (Or.inl rfl) (frozen_stats P hk hpoly) hg hm θ θ₀ hθ f hf
  exact go K le_rfl

theorem transfer_test (mode : Mode) (S : Set ℕ) {k : ℕ} (hk : k ≤ K) (h : P.Mixed S)
    (hp : P.prefix mode S k) (f : Kernel k (count L P.stage k))
    (hf : Admissible S 1 f (P.law k) (fun l => P.star k l)) : P.testCv mode.rate k f := by
  apply transfer_readout P mode S hk (frozen_stats P hk (frozen_poly P S h)) f hf
  simpa only [pow_one] using
    mixed_transfer P mode S hk (Or.inl rfl) (frozen_stats P hk (frozen_poly P S h)) hp.1 hp.2.2
      (fun n W l => P.emp (P.rows k n W) l) (fun l => P.star k l)
      (fun l => hp.2.1 l l.isLt) f hf

end TensorEngine.Programs.RankFree
