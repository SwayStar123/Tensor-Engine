import TensorEngine.Proofs.Programs.Measurable.SeedCont
import TensorEngine.Proofs.VardimRate.BorelTails.ScaledPair

open Filter Finset Topology Matrix

noncomputable section

namespace TensorEngine.Programs.Measurable

variable {ι : Type*} {l : Filter ι} {t : ι → ℝ} {Γ Γ' : ι → ℕ → ℕ → ℝ} {g : ℕ → ℕ → ℝ}

/-- Entrywise tracking of the moving Gram, with exact cancellation on the unobserved blocks. -/
def ScaledGram (l : Filter ι) (t : ι → ℝ) (Γ Γ' : ι → ℕ → ℕ → ℝ) (g : ℕ → ℕ → ℝ) : Prop :=
  ∀ i j, ScaledPair l t (fun z => Γ z i j) (fun z => Γ' z i j) (g i j)

namespace ScaledGram

lemma left (h : ScaledGram l t Γ Γ' g) : Tendsto Γ l (𝓝 g) :=
  tendsto_pi_nhds.2 fun i => tendsto_pi_nhds.2 fun j => (h i j).left

lemma right (h : ScaledGram l t Γ Γ' g) : Tendsto Γ' l (𝓝 g) :=
  tendsto_pi_nhds.2 fun i => tendsto_pi_nhds.2 fun j => (h i j).right

variable {S : Finset ℕ}

private lemma eventually_unit (h : Tendsto Γ l (𝓝 g)) (hd : detF S g ≠ 0) :
    ∀ᶠ z in l, IsUnit (gramMat (Γ z) S) := by
  filter_upwards [((continuous_detF S).continuousAt.tendsto.comp h).eventually (isOpen_ne.mem_nhds hd)]
    with z hz
  exact (isUnit_iff_isUnit_det _).2 (isUnit_iff_ne_zero.2 hz)

/-- The resolvent identity costs no extra power of the requested tolerance. -/
lemma inv (h : ScaledGram l t Γ Γ' g) (hd : detF S g ≠ 0) (i j : S) :
    ScaledPair l t (fun z => (gramMat (Γ z) S)⁻¹ i j)
      (fun z => (gramMat (Γ' z) S)⁻¹ i j) ((gramMat g S)⁻¹ i j) := by
  have he {Δ : ι → ℕ → ℕ → ℝ} (hΔ : Tendsto Δ l (𝓝 g)) (a b : S) :
      Tendsto (fun z => (gramMat (Δ z) S)⁻¹ a b) l (𝓝 ((gramMat g S)⁻¹ a b)) :=
    tendsto_pi_nhds.1 (tendsto_pi_nhds.1 ((continuousAt_gramMat_inv S hd).tendsto.comp hΔ) a) b
  refine ⟨he h.left i j,he h.right i j,?_⟩
  let R := fun z => (gramMat (Γ z) S)⁻¹
  let T := fun z => (gramMat (Γ' z) S)⁻¹
  let E := fun (z : ι) (a b : S) => (Γ' z a b - Γ z a b) / t z
  have hdif (a b : S) : Tendsto (fun z => E z a b) l (𝓝 0) := by
    simpa only [E,← neg_div,neg_sub,neg_zero] using (h a b).error.neg
  have hsum : Tendsto (fun z => ∑ b : S, (∑ a : S, R z i a * E z a b) * T z b j) l (𝓝 0) := by
    have h₁ (b : S) : Tendsto (fun z => ∑ a : S, R z i a * E z a b) l (𝓝 0) := by
      simpa only [mul_zero,sum_const_zero] using tendsto_finsetSum univ
        (fun a _ => (he h.left i a).mul (hdif a b))
    simpa only [zero_mul,sum_const_zero] using tendsto_finsetSum univ
      (fun b _ => (h₁ b).mul (he h.right b j))
  refine hsum.congr' ?_
  filter_upwards [eventually_unit h.left hd,eventually_unit h.right hd] with z h₁ h₂
  rw [← Matrix.sub_apply,Matrix.inv_sub_inv (iff_of_true h₁ h₂)]
  simp only [Matrix.mul_apply,Matrix.sub_apply,gramMat,Matrix.of_apply,sum_div,sum_mul,E,R,T]
  exact sum_congr rfl fun b _ => sum_congr rfl fun a _ => by ring

lemma solve (h : ScaledGram l t Γ Γ' g) (hd : detF S g ≠ 0)
    {B B' : ι → ℕ → ℝ} {b : ℕ → ℝ}
    (hb : ∀ i, ScaledPair l t (fun z => B z i) (fun z => B' z i) (b i)) (j : ℕ) :
    ScaledPair l t (fun z => solveMat (Γ z) S (B z) j)
      (fun z => solveMat (Γ' z) S (B' z) j) (solveMat g S b j) := by
  unfold solveMat
  by_cases hj : j ∈ S
  · simp only [hj,dite_true,mulVec,dotProduct]
    apply ScaledPair.sum
    exact fun i _ => (h.inv hd ⟨j,hj⟩ i).mul (hb i)
  · simp only [hj,dite_false]
    exact ScaledPair.same _ tendsto_const_nhds

end ScaledGram

end TensorEngine.Programs.Measurable
