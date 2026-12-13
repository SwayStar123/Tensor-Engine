/- Prefix invariants. A countable menu lets the later coefficient choices use a common high-probability event. -/
import TensorEngine.Proofs.DyckTracking.High
import TensorEngine.Proofs.DyckTracking.Grid
import TensorEngine.Proofs.BorelFeedback.VarDim.RankFreeLocalization
import TensorEngine.Proofs.BorelFeedback.VarDim.HybridWindowEnvelope

open MeasureTheory ProbabilityTheory Finset Filter Real
open scoped ENNReal Topology Classical

noncomputable section

namespace TensorEngine.DyckTracking

open BorelFeedback BorelFeedback.VarDim Programs Programs.Measurable VardimReal VardimReal.Forward

variable {C : Type} [Fintype C] [DecidableEq C] [Nonempty C] {M K k t : ℕ} {R : ℝ} {U : Usage C M}

variable {I : Type} {v : I → ℕ} {a : C} {p : ℕ} {A : ℝ} {w : ℕ → ℝ} {f : Row k → ℝ}

def Reads (U : Usage C M) (a : C) (f : Row k → ℝ) :=
  ∀ u v, (∀ j : Fin k, U.skeleton.outputClass j = a → u j = v j) → f u = f v

omit [Fintype C] [Nonempty C] in
lemma Reads.mask (hf : Reads U a f) (u) : f (U.skeleton.mask a u) = f u :=
  hf _ _ fun j hj => by simp [VarDim.Program.mask, hj]

omit [DecidableEq C] [Fintype C] [Nonempty C] in
lemma Reads.kernel {f : Row (k+1) → ℝ} {m : Row k → ℝ} (hf : Reads U a f) (hm : Reads U a m) (s) :
    Reads U a (kernel m s f) := by
  intro u v huv
  unfold DyckTracking.kernel
  rw [hm u v huv]
  refine integral_congr_ae (ae_of_all _ fun z => hf _ _ fun j => ?_)
  cases j using Fin.lastCases with
  | last => simp [append]
  | cast j => simpa [append] using huv j

omit [Fintype C] [Nonempty C] in
lemma gate_reads (U : Usage C M) (k) : Reads U (U.skeleton.inputClass k) (gate U k) := by
  intro u v huv
  have he : U.skeleton.mask (U.skeleton.inputClass k) u = U.skeleton.mask (U.skeleton.inputClass k) v := by
    funext j
    simp only [VarDim.Program.mask]
    split_ifs with hj
    exacts [huv j hj,rfl]
  unfold gate VarDim.Program.gate
  rw [he]

omit [DecidableEq C] [Fintype C] [Nonempty C] in
lemma tag_reads (h : U.skeleton.outputClass t = a) : Reads (k := k) U a fun u => eg u t := by
  intro u v huv
  unfold eg
  split_ifs with ht
  exacts [huv ⟨t,ht⟩ h,rfl]

structure Test (U : Usage C M) (a : C) (A : ℝ) (p : ℕ) (f : Row k → ℝ) : Prop where
  reads : Reads U a f
  meas : Measurable f
  growth : ∀ u, |f u| ≤ A * (1 + ‖u‖)^p

def tag (t : ℕ) (f : Row k → ℝ) := fun u => eg u t * f u

omit [DecidableEq C] [Fintype C] [Nonempty C] in
lemma Test.tagged (hf : Test U a A p f) (ht : U.skeleton.outputClass t = a) :
    Test U a A (p+1) (tag t f) := by
  refine ⟨fun u v h => congrArg₂ (· * ·) (tag_reads ht u v h) (hf.reads u v h),
    (measurable_eg k t).mul hf.meas, fun u => ?_⟩
  have he : |eg u t| ≤ 1 + ‖u‖ := by
    unfold eg
    split_ifs with h
    · exact (norm_eq_abs _).symm.trans_le ((norm_le_pi_norm u _).trans (le_add_of_nonneg_left zero_le_one))
    · rw [abs_zero]
      positivity
  rw [tag, abs_mul, pow_succ, ← mul_assoc, mul_comm _ (1 + ‖u‖)]
  exact mul_le_mul he (hf.growth u) (abs_nonneg _) (by positivity)

def gain (i : Region U K R) (k t : ℕ) (a : C) (w : ℕ → ℝ) :=
  budget U i.val k t w + floorScale i a

def follows (x : Sample U K R k) (a : C) (f : Row k → ℝ) := emp x a f - pop x.i f

def Accurate (v : I → ℕ) (r : Region U K R → I → ℝ) (Y : Sample U K R k → I → ℝ) :=
  ∀ ε : ℝ, 0 < ε → ∀ᶠ x in high U K R k, ∀ j, |Y x j| ≤ ε * (v j : ℝ) * r x.i j

def Plain (U : Usage C M) (K : ℕ) (R : ℝ) (k : ℕ) (a : C) : Prop :=
  ∀ {I : Type} [Countable I] (v : I → ℕ), Tariff I v → ∀ A : ℝ, 0 ≤ A → ∀ p : ℕ,
    ∀ F : Region U K R → I → Row k → ℝ, (∀ i j, Test U a A p (F i j)) →
    Accurate v (fun _ _ => 1) (fun x j => follows x a (F x.i j))

def Signed (U : Usage C M) (K : ℕ) (R : ℝ) (k : ℕ) (a : C) (t : ℕ) : Prop :=
  ∀ {I : Type} [Countable I] (v : I → ℕ), Tariff I v → ∀ A : ℝ, 0 ≤ A → ∀ p : ℕ,
    ∀ (F : Region U K R → I → Row k → ℝ) (w : Region U K R → I → ℕ → ℝ),
    (∀ i j, Reads U a (F i j)) → (∀ i j, Osc A p (w i j) (F i j)) →
    (∃ W : ℝ, ∀ i j l, w i j l ≤ W) →
    Accurate v (fun i j => gain i k t a (w i j)) (fun x j => follows x a (tag t (F x.i j)))

def Avoids (U : Usage C M) (K : ℕ) (R : ℝ) (k : ℕ) (a : C) : Prop :=
  ∀ F : Region U K R → Row k → ℝ, (∀ i, Measurable (F i)) → (∀ i, Reads U a (F i)) →
    (∀ i, F i =ᵐ[laws U K R k i] 0) →
      ∀ᶠ x in high U K R k, ∀ j : Fin (Width x.i.val), j.val < width x.i a → F x.i (rows x j) = 0

structure Tracks (U : Usage C M) (K : ℕ) (R : ℝ) (k : ℕ) : Prop where
  plain : ∀ a, Plain U K R k a
  signed : ∀ a t, t < k → U.skeleton.outputClass t = a → U.partners t = ∅ → Signed U K R k a t
  avoids : ∀ a, Avoids U K R k a

lemma unit_tariff : Tariff Unit (fun _ => 1) := ⟨fun _ => Nat.zero_lt_one,by simp⟩

lemma Tracks.test (H : Tracks U K R k) (hr : Reads U a f) (hm : Measurable f) (hg : PolyBounded f)
    {ε : ℝ} (he : 0 < ε) : ∀ᶠ x in high U K R k, |follows x a f| ≤ ε := by
  obtain ⟨B,hB,d,hb⟩ := hg.exists_nonneg
  have ht := H.plain a _ unit_tariff B hB d (fun _ _ => f) (fun _ _ => ⟨hr,hm,hb⟩) ε he
  exact ht.mono fun x hx => by simpa using hx ()

def energy (U : Usage C M) (a : C) (p : ℕ) (u : Row k) := (1 + ‖U.skeleton.mask a u‖)^p

lemma Tracks.energy (H : Tracks U K R k) (hp : Population U K R k) (a : C) (p : ℕ) :
    ∃ B : ℝ, 0 < B ∧ ∀ᶠ x in high U K R k, emp x a (energy U a p) ≤ B := by
  obtain ⟨B,hB,hb⟩ := hp.regular.moments p
  let f := DyckTracking.energy (k := k) U a p
  have hm : Measurable f := (measurable_const.add (measurable_mask (P := U.skeleton) a).norm).pow_const _
  have hr : Reads U a f := by
    intro u v h
    have e : U.skeleton.mask a u = U.skeleton.mask a v := by
      funext i
      unfold VarDim.Program.mask
      split_ifs with hi
      exacts [h i hi, rfl]
    simp only [f,DyckTracking.energy,e]
  have hg (u) : |f u| ≤ (1 + ‖u‖)^p := by
    unfold f DyckTracking.energy
    rw [abs_of_nonneg (by positivity)]
    exact pow_le_pow_left₀ (by positivity) (add_le_add le_rfl (norm_window_mask_le _ _)) _
  have hT := H.test hr hm ⟨1,p,fun u => by simpa using hg u⟩ one_pos
  refine ⟨B+1,by positivity,hT.mono fun x hx => ?_⟩
  have he : pop x.i f ≤ B := (integral_mono_of_nonneg (ae_of_all _ fun u => by
    change 0 ≤ (1 + ‖U.skeleton.mask a u‖)^p
    positivity) (hp.regular.poly x.i p) (ae_of_all _ fun u => (le_abs_self _).trans (hg u))).trans (hb x.i)
  exact (sub_le_iff_le_add'.mp (le_of_abs_le hx)).trans (add_le_add he le_rfl)

end TensorEngine.DyckTracking
