/- TP4b Rem 2.6.11's vector half on Setup 2.6.4 for every Def 2.6.1 program (G10): the tensor W_q triangle through
   the rows at the scalars' limit c*, on the same non-Gaussian draw (`nexort_rows_scalar_lp_rate`), on a Gaussian
   draw (`nexort_rows_nongaussian`) and against the kets (`rows_wasserstein`). -/
import TensorEngine.Proofs.Programs.OuterNG.General.Rows
import TensorEngine.Proofs.Programs.OuterNG.Gluing
import TensorEngine.Proofs.Programs.OuterNG.Staged.Coupling
import TensorEngine.Proofs.Programs.OuterNG.Staged.Nexort

open MeasureTheory Filter Topology
open scoped ENNReal

noncomputable section

namespace TensorEngine.Programs.OuterNG

open OuterAS OuterRate

variable {M V d : ℕ} {S : Type*} [MeasurableSpace S] {μ : Measure S} [IsProbabilityMeasure μ]
    {X : ∀ n, S → PrimitiveDraw M V n}

/-- Selecting rows' columns at fixed scalars commutes with a measure-preserving draw. -/
private lemma map_rows_col {r m n : ℕ} {Ω : Type*} [MeasurableSpace Ω] {ν : Measure Ω}
    {L : Measure (PrimitiveDraw M V n)} {Y : Ω → PrimitiveDraw M V n} (hY : MeasurePreserving Y ν L)
    (P : PrimitiveProgram M V r) (K : ℕ) (c : Fin r → ℝ) (σ : Fin m → Fin (K + K)) :
    (ν.map fun ω α j => P.rows K c (Y ω) α (σ j)) = L.map fun x α j => P.rows K c x α (σ j) := by
  have hsel : Measurable fun x : PrimitiveDraw M V n => fun α j => P.rows K c x α (σ j) :=
    measurable_pi_iff.2 fun α => measurable_pi_iff.2 fun j =>
      (measurable_pi_apply (σ j)).comp ((measurable_pi_apply α).comp (measurable_rows P K c n))
  rw [← hY.map_eq, Measure.map_map hsel hY.measurable]
  rfl

/-- Rem 2.6.11's vector half [TP4b:1244-1246, 4413-4423] on Setup 2.6.4 [TP4b:1073-1090]: as
    `nexort_vector_wasserstein` (same (+) and (=), initial Õ in Lᵖ), for every polynomially smooth program on
    non-Gaussian draws, a matrix reused on its own outputs, in both orientations, tied or in a backward pass
    included (tp4b 9a#31). -/
theorem nexort_vector_wasserstein_nongaussian {θ : ℕ → S → Fin d → ℝ} {c₀ : Fin d → ℝ} {a b : ℕ}
    (N : Nexort M V d a b) (hS : N.Smooth) (E : EntryLaws M)
    (hX : ∀ n, MeasurePreserving (X n) μ (drawLaw E V n)) (hm : ∀ n, AEMeasurable (θ n) μ)
    (hθ : LpRootRate μ (fun n ω => ‖θ n ω - c₀‖)) {v : Fin b → ℝ} (hv : (N.hist hS.pl).KetLimit c₀ v)
    {Ω : Type*} [MeasurableSpace Ω] (ρ : Measure Ω) [IsProbabilityMeasure ρ] {zh Z H : Ω → Fin a → ℝ}
    (hk : (N.prog hS.pl).KetClauses v ρ zh Z H) (q : ℝ) (hq : 1 ≤ q) (ε : ℝ) (hε : 0 < ε) :
    Tendsto (fun n : ℕ => (n : ℝ≥0∞) ^ ((1 / 2 : ℝ) - ε) * tensorWasserstein q
      (μ.map fun ω => (N.exec (X n ω) (θ n ω)).1)
      (Measure.pi fun _ : Fin n => ρ.map fun ω j => Fin.append (Z ω) (H ω) (N.col j))) atTop (𝓝 0) := by
  obtain rfl := (ScalarHistory.ketLimit_iff c₀ _ v).1 hv
  let P := N.prog hS.pl
  let c := (N.hist hS.pl).limit c₀
  have hvec (n : ℕ) (ω : S) : (N.exec (X n ω) (θ n ω)).1 =
      fun α j => P.rows a ((N.hist hS.pl).eval (X n ω) (θ n ω)) (X n ω) α (N.col j) :=
    (Nexort.compile_exec N hS.pl _ _).2
  simp only [hvec, Nexort.map_col_ket hS.pl hk]
  have hmc := aemeasurable_history (N.hist hS.pl) (fun n => (hX n).measurable) hm
  -- Leg R1: on the same draw, rows at the fed-back scalars against rows at c.
  have h₁ := (lpRootRate_iff.1 (nexort_rows_scalar_lp_rate N hS hX
    (nongaussian_history_lp_rate E (N.hist hS.pl) hX hm (N.hist_smooth hS hS.pl) hθ) hmc)).tensorWasserstein
    (A := fun n ω => P.rows a ((N.hist hS.pl).eval (X n ω) (θ n ω)) (X n ω)) (B := fun n ω => P.rows a c (X n ω))
    (fun n => (measurable_primitive_rows P a n).comp_aemeasurable ((hX n).aemeasurable.prodMk (hmc n)))
    (fun n => (measurable_rows P a c n).comp_aemeasurable (hX n).aemeasurable) N.col hq hε
  -- The Gaussian leg: Setup 2.6.3 draws at the fixed scalars c, one width per coordinate of the product space.
  have hG (n : ℕ) := measurePreserving_eval_infinitePi (fun n => primitiveLaw M V n) n
  have h₃ := rows_wasserstein P a N.col (X := fun n (x : ∀ n, PrimitiveDraw M V n) => x n) (θ := fun _ _ => c)
    (c₀ := c) hG (fun _ => aemeasurable_const)
    (lpRootRate_iff.2 (by simpa only [sub_self, norm_zero] using OTilde.zero)) q hq ε hε
  beta_reduce at h₁ h₃
  simp only [fun n => map_rows_col (hX n) P a c N.col] at h₁
  simp only [fun n => map_rows_col (hG n) P a c N.col] at h₃
  have hlim := (h₁.add (nexort_rows_nongaussian N hS E c hq hε)).add h₃
  rw [add_zero, add_zero] at hlim
  refine tendsto_of_tendsto_of_tendsto_of_le_of_le tendsto_const_nhds hlim (fun _ => zero_le) fun n => ?_
  rw [← mul_add, ← mul_add]
  exact mul_le_mul_right ((tensorWasserstein_triangle hq _ _ _).trans
    (add_le_add_left (tensorWasserstein_triangle hq _ _ _) _)) _

/-- Backprop through W (the shape Wᵀψ(Wx)) and reuse on its own outputs: one Gaussian input vector x and one initial scalar θ (d = 1);
    h = Wx; the Avg of h fed back as a scalar; u = tanh(h + θ + Avg h); then Wᵀu (both orientations, on a vector
    depending on W) and Wu (reuse on its own outputs). -/
def tanhBackprop : Nexort 1 1 1 5 2 :=
  ((((Nexort.init.matMul 0 false 0).avg 1).outer 0 fun u => Real.tanh (u 1 + u 2 + u 3)).matMul 0 true 2).matMul
    0 false 2

/-- The backprop witness is polynomially smooth and not staged, and on independent sign matrices with
    θ = 1 + n^-1/2 → c₀ = 1 its executed vectors are within Õ(n^-1/2) of n iid Lean kets in every tensor W_q.
    Covered: an initial scalar read by a kernel at an Lᵖ root rate; a fed-back Avg; one matrix in both orientations
    and reused on its own outputs. Not covered: a random initial scalar, an OuterNonlin of order r ≥ 1, several
    matrices. -/
theorem nexort_vector_wasserstein_nongaussian_witness :
    tanhBackprop.Smooth ∧ ¬ tanhBackprop.Staged ∧ ∀ (h : tanhBackprop.PL) (q : ℝ), 1 ≤ q → ∀ ε : ℝ, 0 < ε →
      Tendsto (fun n : ℕ => (n : ℝ≥0∞) ^ ((1 / 2 : ℝ) - ε) * tensorWasserstein q
        ((Measure.infinitePi fun n => drawLaw (rademacherEntries 1) 1 n).map
          fun x => (tanhBackprop.exec (x n) fun _ => 1 + (n : ℝ) ^ (-(1 / 2 : ℝ))).1)
        (Measure.pi fun _ : Fin n => (ketLaw (tanhBackprop.prog h).encoded ((tanhBackprop.hist h).limit 1) 5).map
          fun u j => u (tanhBackprop.col j))) atTop (𝓝 0) := by
  have hS : tanhBackprop.Smooth := ⟨trivial, (Univ.polySmooth_comp_coord Univ.contDiff_tanh
    Univ.iteratedDeriv_tanh_bound (0 : Fin 1)).comp_real
    (((Univ.polySmooth_coord 1).add (Univ.polySmooth_coord 2)).add (Univ.polySmooth_coord 3))⟩
  have hT : ¬ tanhBackprop.Staged := by
    simp [tanhBackprop, Nexort.Staged, Nexort.first, Nexort.stop, Nexort.flag]
  refine ⟨hS, hT, fun h q hq ε hε => ?_⟩
  obtain ⟨zHat, hk, -⟩ := (nexort_ket_law.{0, 0} (tanhBackprop.prog h) ((tanhBackprop.hist h).limit 1) 5).1
  rw [← Nexort.map_col_ket h hk]
  have hθ := (OTilde.const (ν := fun _ => Measure.infinitePi fun n => drawLaw (rademacherEntries 1) 1 n) 1).width_mul
    (-(1 / 2))
  rw [zero_add] at hθ
  refine nexort_vector_wasserstein_nongaussian _ hS (rademacherEntries 1)
    (X := fun n (x : ∀ n, PrimitiveDraw 1 1 n) => x n) (c₀ := 1) (fun n => measurePreserving_eval_infinitePi _ n)
    (fun _ => aemeasurable_const) (lpRootRate_iff.2 (hθ.mono (fun _ => aestronglyMeasurable_const) fun n _ => ?_))
    ((ScalarHistory.ketLimit_iff 1 _ _).2 rfl) (stdPi 5) hk q hq ε hε
  have hr : (fun _ : Fin 1 => 1 + (n : ℝ) ^ (-(1 / 2 : ℝ))) - 1 = fun _ => (n : ℝ) ^ (-(1 / 2 : ℝ)) :=
    funext fun _ => by simp
  rw [hr, pi_norm_const, abs_norm, mul_one, Real.norm_of_nonneg (Real.rpow_nonneg n.cast_nonneg _)]

end TensorEngine.Programs.OuterNG
