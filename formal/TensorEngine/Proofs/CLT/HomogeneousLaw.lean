/- The energy of a finite-depth homogeneous Gaussian MLP has exactly the law of a product of
   independent empirical Gaussian energies. This identifies the executed network for fluctuation CLTs. -/
import TensorEngine.Proofs.Rates.Hom
import TensorEngine.Proofs.Programs.Plumbing

open MeasureTheory ProbabilityTheory Filter Topology

noncomputable section

namespace TensorEngine.CLT

open Limits Programs Rates

/-- The energy multiplier supplied by one independent standard Gaussian layer. -/
def homFactor (φ : ℝ → ℝ) {n : ℕ} (z : Fin n → ℝ) : ℝ :=
  (∑ i, φ (z i) ^ 2) / n

/-- Independent layer factors on an n by l array of standard Gaussian samples. -/
def homEnergy (σ : ℝ) (φ : ℝ → ℝ) (q0 : ℝ) (n l : ℕ) (E : Fin n → Fin l → ℝ) : ℝ :=
  q0 * σ ^ (2 * l) * ∏ j : Fin l, homFactor φ (fun i => E i j)

lemma measurable_homFactor {φ : ℝ → ℝ} (hφ : Measurable φ) (n : ℕ) :
    Measurable (homFactor φ (n := n)) :=
  (Finset.measurable_sum _ fun i _ => (hφ.comp (measurable_pi_apply i)).pow_const 2).div_const _

lemma measurable_homEnergy {φ : ℝ → ℝ} (hφ : Measurable φ) (σ q0 : ℝ) (n l : ℕ) :
    Measurable (homEnergy σ φ q0 n l) := by
  unfold homEnergy
  refine Measurable.const_mul (Finset.measurable_prod _ fun j _ => ?_) _
  exact (measurable_homFactor hφ n).comp (measurable_pi_iff.2 fun i =>
    (measurable_pi_apply j).comp (measurable_pi_apply i))

lemma homEnergy_snoc {n l : ℕ} (σ q0 : ℝ) (φ : ℝ → ℝ)
    (E : Fin n → Fin l → ℝ) (z : Fin n → ℝ) :
    homEnergy σ φ q0 n (l + 1) (snocCol (E, z)) =
      σ ^ 2 * homEnergy σ φ q0 n l E * homFactor φ z := by
  unfold homEnergy
  rw [Fin.prod_univ_castSucc]
  simp only [snocCol, Fin.snoc_castSucc, Fin.snoc_last]
  rw [Nat.mul_add, pow_add, Nat.mul_one]
  ring

/-- Conditioning a homogeneous layer on its input leaves one independent empirical-energy factor. -/
theorem homogeneous_layer_energy_law {φ : ℝ → ℝ}
    (hh : ∀ c y : ℝ, 0 ≤ c → φ (c * y) = c * φ y)
    {n d : ℕ} (σ : ℝ) (a : Fin d → ℝ) :
    (weightLaw n d).map (fun W => Ops.meanSquare n
      (fun i => φ (Ops.linear (σ / Real.sqrt d) W a i))) =
    (stdPi n).map (fun z => σ ^ 2 * Ops.meanSquare d a * homFactor φ z) := by
  have hφ : Measurable φ := (lip_continuous (hom_lip hh)).measurable
  let V := (σ ^ 2 * Ops.meanSquare d a).toNNReal
  let S : (Fin n → ℝ) → (Fin n → ℝ) := fun z i => (NNReal.sqrt V : ℝ) * z i
  have hS : Measurable S := measurable_pi_iff.2 fun i =>
    (measurable_pi_apply i).const_mul _
  have hΨ : Measurable (fun y : Fin n → ℝ => Ops.meanSquare n (fun i => φ (y i))) := by
    have he : (fun y : Fin n → ℝ => Ops.meanSquare n (fun i => φ (y i))) = homFactor φ := by
      funext y
      exact Ops.meanSquare_eq n (fun i => φ (y i))
    rw [he]
    exact measurable_homFactor hφ n
  have hlin : Measurable (fun W : Fin n → Fin d → ℝ => Ops.linear (σ / Real.sqrt d) W a) := by
    refine measurable_pi_iff.2 fun i => ?_
    simp only [Ops.linear_apply]
    exact (Finset.measurable_sum _ fun j _ =>
      ((measurable_pi_apply j).comp (measurable_pi_apply i)).mul_const _).mul_const _
  have hgauss : (stdPi n).map S = Measure.pi (fun _ : Fin n => gaussianReal 0 V) := by
    have hmap := Measure.pi_map_pi (μ := fun _ : Fin n => gaussianReal 0 1)
      (f := fun _ z => (NNReal.sqrt V : ℝ) * z)
      (fun _ => (measurable_const_mul _).aemeasurable)
    simpa only [stdPi, S, ← gaussianReal_eq_map_sqrt V] using hmap
  have hnorm : ∀ z, Ops.meanSquare n (fun i => φ (S z i)) =
      σ ^ 2 * Ops.meanSquare d a * homFactor φ z := by
    intro z
    simp only [Ops.meanSquare_eq, S, hh _ _ (NNReal.coe_nonneg _), mul_pow,
      ← Finset.mul_sum, homFactor]
    rw [← NNReal.coe_pow, NNReal.sq_sqrt, Real.coe_toNNReal _
      (mul_nonneg (sq_nonneg _) (Ops.meanSquare_nonneg _ _))]
    rw [Ops.meanSquare_eq]
    ring
  calc
    (weightLaw n d).map (fun W => Ops.meanSquare n (fun i => φ (Ops.linear (σ / Real.sqrt d) W a i)))
      = ((weightLaw n d).map (fun W => Ops.linear (σ / Real.sqrt d) W a)).map
          (fun y => Ops.meanSquare n (fun i => φ (y i))) := (Measure.map_map hΨ hlin).symm
    _ = (Measure.pi fun _ : Fin n => gaussianReal 0 V).map
          (fun y => Ops.meanSquare n (fun i => φ (y i))) := by
      rw [map_linear_gaussian, factor_sq_sum]
    _ = ((stdPi n).map S).map (fun y => Ops.meanSquare n (fun i => φ (y i))) := by rw [hgauss]
    _ = (stdPi n).map (fun z => σ ^ 2 * Ops.meanSquare d a * homFactor φ z) := by
      rw [Measure.map_map hΨ hS]
      congr 1
      funext z
      exact hnorm z

/-- The executed homogeneous MLP energy has the independent-product law at every depth and width. -/
theorem homogeneous_energy_law {φ : ℝ → ℝ}
    (hh : ∀ c y : ℝ, 0 ≤ c → φ (c * y) = c * φ y)
    (d0 n : ℕ) (σ : ℝ) (x : Fin d0 → ℝ) : ∀ l,
    (law d0 n l).map (fun ω => Ops.meanSquare (fanIn d0 n l) (post d0 n σ φ x l ω)) =
      (weightLaw n l).map (homEnergy σ φ (Ops.meanSquare d0 x) n l) := by
  have hφ : Measurable φ := (lip_continuous (hom_lip hh)).measurable
  intro l
  induction l with
  | zero =>
      change (law d0 n 0).map (fun _ => Ops.meanSquare d0 x) =
        (weightLaw n 0).map (fun E : Fin n → Fin 0 → ℝ => Ops.meanSquare d0 x * σ ^ (2 * 0) *
          ∏ j : Fin 0, homFactor φ (fun i => E i j))
      simp
  | succ l ih =>
      let R : Space d0 n l → ℝ := fun ω =>
        Ops.meanSquare (fanIn d0 n l) (post d0 n σ φ x l ω)
      let F : ℝ × (Fin n → ℝ) → ℝ := fun p => σ ^ 2 * p.1 * homFactor φ p.2
      have hR : Measurable R := measurable_ms_post d0 n σ hφ x l
      have hF : Measurable F := (measurable_fst.const_mul _).mul
        ((measurable_homFactor hφ n).comp measurable_snd)
      have hleft : (law d0 n (l + 1)).map
          (fun ω => Ops.meanSquare (fanIn d0 n (l + 1)) (post d0 n σ φ x (l + 1) ω)) =
          ((law d0 n l).prod (stdPi n)).map (F ∘ Prod.map R id) := by
        apply map_prod_congr
        · exact measurable_ms_post d0 n σ hφ x (l + 1)
        · exact hF.comp (hR.prodMap measurable_id)
        · intro ω
          exact homogeneous_layer_energy_law hh σ (post d0 n σ φ x l ω)
      rw [hleft, ← Measure.map_map hF (hR.prodMap measurable_id),
        ← Measure.map_prod_map _ _ hR measurable_id, Measure.map_id]
      change (((law d0 n l).map R).prod (stdPi n)).map F = _
      rw [ih]
      have hp := Measure.map_prod_map (weightLaw n l) (stdPi n)
        (measurable_homEnergy hφ σ (Ops.meanSquare d0 x) n l) measurable_id
      rw [Measure.map_id] at hp
      rw [hp, Measure.map_map hF
        ((measurable_homEnergy hφ σ (Ops.meanSquare d0 x) n l).prodMap measurable_id)]
      rw [← (measurePreserving_snocCol n l).map_eq,
        Measure.map_map (measurable_homEnergy hφ σ (Ops.meanSquare d0 x) n (l + 1))
          (measurable_snocCol n l)]
      congr 1
      funext p
      exact (homEnergy_snoc σ (Ops.meanSquare d0 x) φ p.1 p.2).symm

#print axioms homogeneous_layer_energy_law
#print axioms homogeneous_energy_law

end TensorEngine.CLT
