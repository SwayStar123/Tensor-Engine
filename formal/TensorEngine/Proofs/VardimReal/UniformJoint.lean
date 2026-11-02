import TensorEngine.Proofs.VardimReal.ComplementPart
import TensorEngine.Proofs.VardimReal.UniformMoments

open MeasureTheory ProbabilityTheory
open scoped ENNReal

noncomputable section

namespace TensorEngine.VardimReal

/-! ### Transfer to the product of the weight space and the initial-data space -/

section Product

variable {Ω₁ Ω₂ : Type*} [MeasurableSpace Ω₁] [MeasurableSpace Ω₂] {P : Measure Ω₁}
  {μ : Measure Ω₂} [IsProbabilityMeasure P] [IsProbabilityMeasure μ]

/-- A function of the first factor is independent of a function of the second. -/
theorem indepFun_fst_snd_comp {V : Ω₁ → ℝ} {e : Ω₂ → ℝ} (hV : Measurable V) (he : Measurable e) :
    IndepFun (fun p : Ω₁ × Ω₂ => V p.1) (fun p => e p.2) (P.prod μ) :=
  indepFun_prod hV he

omit [IsProbabilityMeasure P] in
/-- Norms of a function of the first factor do not see the second. -/
theorem eLpNorm_comp_fst {f : Ω₁ → ℝ} (hf : Measurable f) (q : ℝ≥0∞) :
    eLpNorm (fun p : Ω₁ × Ω₂ => f p.1) q (P.prod μ) = eLpNorm f q P := by
  rw [show (fun p : Ω₁ × Ω₂ => f p.1) = f ∘ Prod.fst from rfl,
    ← eLpNorm_map_measure hf.aestronglyMeasurable measurable_fst.aemeasurable,
    (measurePreserving_fst (μ := P) (ν := μ)).map_eq]

/-- Norms of a function of the second factor do not see the first. -/
theorem eLpNorm_comp_snd {f : Ω₂ → ℝ} (hf : Measurable f) (q : ℝ≥0∞) :
    eLpNorm (fun p : Ω₁ × Ω₂ => f p.2) q (P.prod μ) = eLpNorm f q μ := by
  rw [show (fun p : Ω₁ × Ω₂ => f p.2) = f ∘ Prod.snd from rfl,
    ← eLpNorm_map_measure hf.aestronglyMeasurable measurable_snd.aemeasurable,
    (measurePreserving_snd (μ := P) (ν := μ)).map_eq]

omit [IsProbabilityMeasure P] in
/-- The tail event of the first factor has the same mass on the product. -/
theorem prod_tail_eq {V : Ω₁ → ℝ} (hV : Measurable V) (K : ℝ) :
    (P.prod μ) {p : Ω₁ × Ω₂ | K < V p.1} = P {ω | K < V ω} := by
  exact (measurePreserving_fst (μ := P) (ν := μ)).measure_preimage
    (measurableSet_lt (f := fun _ => K) measurable_const hV).nullMeasurableSet

/-- p7c (3.19) with the weights and the initial data on separate probability spaces: the bound
`‖1_{V>K} h‖_{L^{2a}} ≤ √(Rr/2) E I (o⁺)^d` on `P ⊗ μ` from marginal bounds on `V` under `P` and `e` under
`μ`; this is the form round C of the VarDim uniform-moment theorem composes with (2.3), (2.4). -/
theorem complement_moment_of_marginals {V : Ω₁ → ℝ} {e : Ω₂ → ℝ} {h : Ω₁ × Ω₂ → ℝ}
    (hV : Measurable V) (he : Measurable e) (hh : Measurable h) (hV0 : ∀ ω, 0 ≤ V ω)
    (he0 : ∀ ω, 0 ≤ e ω) {R ν K Ecoef Ip Op : ℝ} {a d : ℕ} (hR : 0 ≤ R) (hν : 0 ≤ ν)
    (ha : 1 ≤ a) (hd : 1 ≤ d) (hEc : 0 ≤ Ecoef) (hIp : 0 ≤ Ip) (hOp : 0 ≤ Op)
    (hS : P {ω | K < V ω} ≤ ENNReal.ofReal (1 / 2 * Real.exp (-(2 * ν))))
    (h317 : ∀ p : Ω₁ × Ω₂, |h p| ≤ Real.sqrt (R * ν) * Ecoef * (1 + V p.1) ^ d * e p.2)
    (hVn : eLpNorm (fun ω => 1 + V ω) (2 * (d * (2 * a)) : ℕ) P ≤ ENNReal.ofReal Op)
    (hen : eLpNorm e (2 * a : ℕ) μ ≤ ENNReal.ofReal Ip) :
    eLpNorm ({p : Ω₁ × Ω₂ | K < V p.1}.indicator h) (2 * a : ℕ) (P.prod μ) ≤
      ENNReal.ofReal (Real.sqrt (R * ((2 * a : ℕ) : ℝ) / 2) * Ecoef * Ip * Op ^ d) := by
  refine eLpNorm_complement_le (P := P.prod μ) (V := fun p : Ω₁ × Ω₂ => V p.1)
    (e := fun p => e p.2) (hV.comp measurable_fst) (he.comp measurable_snd) hh
    (fun p => hV0 _) (fun p => he0 _) (indepFun_fst_snd_comp hV he) hR hν ha hd hEc hIp hOp
    ?_ h317 ?_ ?_
  · rw [prod_tail_eq hV]
    exact hS
  · rw [eLpNorm_comp_fst (f := fun ω => 1 + V ω) (measurable_const.add hV)]
    exact hVn
  · rw [eLpNorm_comp_snd he]
    exact hen

end Product

/-! ### Instance: Gaussian weights `law S N`, `V = opNormMax`, `K = K_*` -/

section Gaussian

variable {C : Type} (S : Spec C) (N : C → ℕ) {Ω₂ : Type*} [MeasurableSpace Ω₂]
  {μ : Measure Ω₂} [IsProbabilityMeasure μ]

/-- p7c (3.19) at `V = opNormMax`, `K = K_*` and the facts (2.3), (2.4): `o⁺ = 1 + K_* + 2√(2d·2a)`.
Round C only supplies the pointwise bound (3.17) and the energy bound `‖e‖_{L^{2a}} ≤ I`. -/
theorem complement_moment_opNormMax {e : Ω₂ → ℝ} {h : (WIdx S N → ℝ) × Ω₂ → ℝ}
    (he : Measurable e) (hh : Measurable h) (he0 : ∀ ω, 0 ≤ e ω) {R ν J Ecoef Ip : ℝ} {a d : ℕ}
    (hB : Balanced N R ν) (hJ : (S.M : ℝ) ≤ J) (hJ1 : 1 ≤ J) (ha : 1 ≤ a) (hd : 1 ≤ d)
    (hEc : 0 ≤ Ecoef) (hIp : 0 ≤ Ip)
    (h317 : ∀ p : (WIdx S N → ℝ) × Ω₂, |h p| ≤
      Real.sqrt (R * ν) * Ecoef * (1 + opNormMax S N p.1) ^ d * e p.2)
    (hen : eLpNorm e (2 * a : ℕ) μ ≤ ENNReal.ofReal Ip) :
    eLpNorm ({p : (WIdx S N → ℝ) × Ω₂ | Kstar R J < opNormMax S N p.1}.indicator h) (2 * a : ℕ)
        ((law S N).prod μ) ≤
      ENNReal.ofReal (Real.sqrt (R * ((2 * a : ℕ) : ℝ) / 2) * Ecoef * Ip *
        (1 + Kstar R J + 2 * Real.sqrt (2 * ((d * (2 * a) : ℕ) : ℝ))) ^ d) := by
  have hR : 0 ≤ R := by linarith [hB.R_one_le]
  have hν : 0 ≤ ν := by linarith [hB.one_le]
  have hK := Kstar_nonneg R J
  refine complement_moment_of_marginals (measurable_opNormMax S N) he hh (opNormMax_nonneg S N)
    he0 hR hν ha hd hEc hIp (by positivity) (opNormMax_tail_Kstar_zero S N hB hJ hJ1) h317 ?_ hen
  exact eLpNorm_add_opNormMax_le S N hB hJ hJ1 (a := d * (2 * a)) (by nlinarith) zero_le_one

end Gaussian

end TensorEngine.VardimReal

#print axioms TensorEngine.VardimReal.complement_moment_of_marginals
#print axioms TensorEngine.VardimReal.complement_moment_opNormMax
