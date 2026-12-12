/- TP4b Rem 2.6.11's vector half on Setup 2.6.4 for every Def 2.6.1 program (G10): the tensor W_q triangle through
   the rows at the scalars' limit c*, on the same non-Gaussian draw (`nexort_rows_scalar_lp_rate`), on a Gaussian
   draw (`nexort_rows_nongaussian`) and against the kets (`rows_wasserstein`). -/
import TensorEngine.Proofs.Programs.OuterNG.General.Rows
import TensorEngine.Proofs.Programs.OuterNG.Staged.Nexort

open MeasureTheory ProbabilityTheory Filter Topology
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

/-- TP4b Rem 2.6.11 vector half on Setup 2.6.4 (Part I §8): for every smooth program (unrestricted matrix reuse),
    executed vectors are within `Õ(n^(-1/2))` of iid ket rows in tensor `W_q` for all `q ≥ 1`. -/
theorem nexort_vector_wasserstein_nongaussian_general {θ : ℕ → S → Fin d → ℝ} {c₀ : Fin d → ℝ} {a b : ℕ}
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

/-- Backprop and self-reuse witness (`M = V = d = 1`): `h = Wx`, scalar `Avg h`, `u = tanh(h + θ + Avg h)`,
    then `Wᵀu` and `Wu`. -/
def tanhBackprop : Nexort 1 1 1 5 2 :=
  (((((Nexort.init (M := 1) (V := 1) (d := 1)).matMul 0 false 0).avg 1).outer 0
    fun u : Fin 4 → ℝ => Real.tanh (u 1 + u 2 + u 3)).matMul 0 true 2).matMul 0 false 2

set_option maxHeartbeats 1000000 in
private lemma tanhBackprop_nondegenerate (h : tanhBackprop.PL) :
    NonDegenerateKets (tanhBackprop.prog h) 5 ((tanhBackprop.hist h).limit 1) := by
  classical
  let P := tanhBackprop.prog h
  let c := (tanhBackprop.hist h).limit 1
  let μ := stdPi 5
  have step0 : P.step ((0 : Fin 5) : ℕ) = .input 0 := rfl
  have step1 : P.step ((1 : Fin 5) : ℕ) = .matMul 0 false 1 := rfl
  have step2 : P.step ((2 : Fin 5) : ℕ) = .register := rfl
  have step3 : P.step ((3 : Fin 5) : ℕ) = .matMul 0 true 1 := rfl
  have step4 : P.step ((4 : Fin 5) : ℕ) = .matMul 0 false 1 := rfl
  have step0' : P.step 0 = .input 0 := step0
  have step1' : P.step 1 = .matMul 0 false 1 := step1
  obtain ⟨⟨hat,hh,hl⟩,hstage,houter⟩ := nexort_ket_clauses P c 5
  let X : (Fin 5 → ℝ) → ℝ := fun ξ => hat ξ 0
  let Y : (Fin 5 → ℝ) → ℝ := fun ξ => hat ξ 1
  let f : ℝ → ℝ := fun y => Real.tanh (y + c 0 + c 1)
  let U := f ∘ Y
  have hZ0 (ξ : Fin 5 → ℝ) : P.encoded.ketZ c ξ 0 = X ξ :=
    ((hl 0).2.2 0 step0).2.1 ξ
  have noOpp (t : Fin 1) : ¬ P.Opp (t : ℕ) 1 := by
    fin_cases t
    simp [PrimitiveProgram.Opp,PrimitiveStep.symbol,step0,step1,step0',step1']
  obtain ⟨a,ha⟩ := (hl 1).1.1
  have hZ1 (ξ : Fin 5 → ℝ) : P.encoded.ketZ c ξ 1 = Y ξ := by
    have hz := (hl 1).1.2 a ha ξ
    have hsum : (∑ t : Fin (↑(1 : Fin 5)), if P.Opp (t : ℕ) (↑(1 : Fin 5)) then
        a t * P.encoded.ketIn c ξ (t.castLE (by decide)) else 0) = 0 := by
      refine Finset.sum_eq_zero fun t _ => if_neg (noOpp t)
    simpa only [Y,hsum,add_zero] using hz
  have hIn1 (ξ : Fin 5 → ℝ) : P.encoded.ketIn c ξ 1 = X ξ := by
    have ho := houter (1 : Fin 5) ξ
    rw [Outer.vlim_of_order_zero _ (show P.encoded.order ((1 : Fin 5) : ℕ) = 0 from rfl)] at ho
    have hp := (hstage (1 : Fin 5) ξ (0 : Fin 1)).1
    change P.encoded.ketRow c 5 1 (fun i => ξ (i.castLE (by decide))) (Fin.castAdd 1 0) =
      P.encoded.ketRow c 5 5 ξ (Fin.castAdd 5 0) at hp
    change P.encoded.ketRow c 5 5 ξ (Fin.natAdd 5 1) =
      P.encoded.ketRow c 5 1 (fun i => ξ (i.castLE (by decide))) (Fin.castAdd 1 0) at ho
    change 1 * P.encoded.ketRow c 5 5 ξ (Fin.natAdd 5 1) = X ξ
    rw [one_mul,ho,hp]
    exact hZ0 ξ
  have hReg2 (ξ : Fin 5 → ℝ) : P.encoded.ketRow c 5 5 ξ (Fin.natAdd 5 2) = U ξ := by
    have ho := houter (2 : Fin 5) ξ
    rw [Outer.vlim_of_order_zero _ (show P.encoded.order ((2 : Fin 5) : ℕ) = 0 from rfl)] at ho
    have hp := (hstage (2 : Fin 5) ξ (1 : Fin 2)).1
    change P.encoded.ketRow c 5 2 (fun i => ξ (i.castLE (by decide))) (Fin.castAdd 2 1) =
      P.encoded.ketRow c 5 5 ξ (Fin.castAdd 5 1) at hp
    change P.encoded.ketRow c 5 5 ξ (Fin.natAdd 5 2) =
      Real.tanh (P.encoded.ketRow c 5 2 (fun i => ξ (i.castLE (by decide)))
        (Fin.castAdd 2 1) + c 0 + c 1) at ho
    rw [ho,hp]
    change f (P.encoded.ketZ c ξ 1) = f (Y ξ)
    rw [hZ1]
  have hIn3 (ξ : Fin 5 → ℝ) : P.encoded.ketIn c ξ 3 = U ξ := by
    have ho := houter (3 : Fin 5) ξ
    rw [Outer.vlim_of_order_zero _ (show P.encoded.order ((3 : Fin 5) : ℕ) = 0 from rfl)] at ho
    have hp := (hstage (3 : Fin 5) ξ (2 : Fin 3)).2
    change P.encoded.ketRow c 5 3 (fun i => ξ (i.castLE (by decide))) (Fin.natAdd 3 2) =
      P.encoded.ketRow c 5 5 ξ (Fin.natAdd 5 2) at hp
    change P.encoded.ketRow c 5 5 ξ (Fin.natAdd 5 3) =
      P.encoded.ketRow c 5 3 (fun i => ξ (i.castLE (by decide))) (Fin.natAdd 3 2) at ho
    change 1 * P.encoded.ketRow c 5 5 ξ (Fin.natAdd 5 3) = U ξ
    rw [one_mul,ho,hp]
    exact hReg2 ξ
  have hIn4 (ξ : Fin 5 → ℝ) : P.encoded.ketIn c ξ 4 = U ξ := by
    have ho := houter (4 : Fin 5) ξ
    rw [Outer.vlim_of_order_zero _ (show P.encoded.order ((4 : Fin 5) : ℕ) = 0 from rfl)] at ho
    have hp := (hstage (4 : Fin 5) ξ (2 : Fin 4)).2
    change P.encoded.ketRow c 5 4 (fun i => ξ (i.castLE (by decide))) (Fin.natAdd 4 2) =
      P.encoded.ketRow c 5 5 ξ (Fin.natAdd 5 2) at hp
    change P.encoded.ketRow c 5 5 ξ (Fin.natAdd 5 4) =
      P.encoded.ketRow c 5 4 (fun i => ξ (i.castLE (by decide))) (Fin.natAdd 4 2) at ho
    change 1 * P.encoded.ketRow c 5 5 ξ (Fin.natAdd 5 4) = U ξ
    rw [one_mul,ho,hp]
    exact hReg2 ξ
  have hX : MemLp X 2 μ := by
    simpa only [show (fun ξ => P.encoded.ketIn c ξ (1 : Fin 5)) = X from funext hIn1]
      using Transcript.memLp_ketIn P c (1 : Fin 5)
  have hU : MemLp U 2 μ := by
    simpa only [show (fun ξ => P.encoded.ketIn c ξ (3 : Fin 5)) = U from funext hIn3]
      using Transcript.memLp_ketIn P c (3 : Fin 5)
  have hx0 : ∫ ξ, X ξ ∂μ = 0 := hh.2.1 0
  have hy0 : ∫ ξ, Y ξ ∂μ = 0 := hh.2.1 1
  have hxsq : ∫ ξ, X ξ ^ 2 ∂μ = 1 := by
    simpa only [X,μ,pow_two,if_pos rfl,ite_true,((hl 0).2.2 0 step0).1,one_mul,integral_const,
      probReal_univ,one_smul] using hh.2.2.1 (0 : Fin 5) (0 : Fin 5)
  have hysq : ∫ ξ, Y ξ ^ 2 ∂μ = 1 := by
    have hc := hh.2.2.1 (1 : Fin 5) (1 : Fin 5)
    simp only [if_pos rfl,ite_true,hIn1] at hc
    exact (show (∫ ξ, Y ξ ^ 2 ∂μ) = ∫ ξ, X ξ ^ 2 ∂μ from by
      simpa only [Y,pow_two] using hc).trans hxsq
  have hXY : IndepFun X U μ := by
    have hi := (hh.2.2.2 (0 : Fin 5)).comp
      (measurable_pi_apply (0 : Fin 5))
      ((show Measurable f by dsimp [f]; fun_prop).comp (measurable_pi_apply (1 : Fin 5)))
    have hneq : (P.step 1).symbol ≠ (P.step 0).symbol := by
      rw [step1',step0']
      simp [PrimitiveStep.symbol]
    simpa [X,Y,U,Function.comp_def,hneq] using hi
  have hcross : ∫ ξ, X ξ * U ξ ∂μ = 0 := by
    rw [hXY.integral_fun_mul_eq_mul_integral hX.aestronglyMeasurable hU.aestronglyMeasurable,hx0,zero_mul]
  have hUsq : 0 < ∫ ξ, U ξ ^ 2 ∂μ := by
    by_contra h
    have huz : (∫ ξ, U ξ ^ 2 ∂μ) = 0 :=
      le_antisymm (le_of_not_gt h) (integral_nonneg fun ξ => sq_nonneg _)
    have hu0 := (integral_eq_zero_iff_of_nonneg (fun ξ => sq_nonneg (U ξ)) hU.integrable_sq).1 huz
    have hya : Y =ᵐ[μ] fun _ => -(c 0 + c 1) := by
      filter_upwards [hu0] with ξ hξ
      have ht : Real.tanh (Y ξ + c 0 + c 1) = 0 := by
        exact sq_eq_zero_iff.mp hξ
      rw [Real.tanh_eq_sinh_div_cosh,div_eq_zero_iff,or_iff_left (Real.cosh_pos _).ne',
        Real.sinh_eq,div_eq_zero_iff,or_iff_left (by norm_num : (2 : ℝ) ≠ 0),sub_eq_zero] at ht
      have hz := Real.exp_injective ht
      linarith
    have hmean := integral_congr_ae hya
    rw [hy0,integral_const,probReal_univ,one_smul] at hmean
    have hyz : Y =ᵐ[μ] 0 := hya.trans (ae_of_all _ fun _ => hmean.symm)
    have hz := integral_congr_ae (hyz.mono fun ξ h => congrArg (·^2) h)
    rw [hysq] at hz
    simpa using hz
  change NonDegenerateKets P 5 c
  intro w t u hu hzero
  have hw : w = 0 := Subsingleton.elim _ _
  subst w
  have hu0 : u 0 = 0 := by
    by_contra h; obtain ⟨s,hs⟩ := hu 0 h; rw [step0] at hs; cases hs
  have hu2 : u 2 = 0 := by
    by_contra h; obtain ⟨s,hs⟩ := hu 2 h; rw [step2] at hs; cases hs
  cases t
  · have hu3 : u 3 = 0 := by
      by_contra h; obtain ⟨s,hs⟩ := hu 3 h; rw [step3] at hs; cases hs
    have hsum (ξ : Fin 5 → ℝ) :
        (∑ k, u k * P.encoded.ketIn c ξ k) = u 1 * X ξ + u 4 * U ξ := by
      rw [Fin.sum_univ_succ,Fin.sum_univ_four]
      norm_num [hu0,hu2,hu3,hIn1,hIn4]
    have hquad (ξ : Fin 5 → ℝ) :
        (u 1 * X ξ + u 4 * U ξ)^2 =
          u 1 ^ 2 * X ξ ^ 2 + (2 * u 1 * u 4 * (X ξ * U ξ) + u 4 ^ 2 * U ξ ^ 2) := by ring
    have : ENNReal.HolderTriple 2 2 1 := ⟨by simp [ENNReal.inv_two_add_inv_two]⟩
    have hI : Integrable (fun ξ => X ξ * U ξ) μ := hX.integrable_mul hU
    simp_rw [hsum,hquad] at hzero
    change (∫ ξ, u 1 ^ 2 * X ξ ^ 2 + (2 * u 1 * u 4 * (X ξ * U ξ) + u 4 ^ 2 * U ξ ^ 2) ∂μ) = 0 at hzero
    have hI' : Integrable (fun ξ => 2 * u 1 * u 4 * (X ξ * U ξ) + u 4 ^ 2 * U ξ ^ 2) μ :=
      (hI.const_mul _).add (hU.integrable_sq.const_mul _)
    rw [integral_add (hX.integrable_sq.const_mul _) hI',
      integral_add (hI.const_mul _) (hU.integrable_sq.const_mul _),integral_const_mul,integral_const_mul,
      integral_const_mul,hxsq,hcross] at hzero
    have hu1 : u 1 = 0 := sq_eq_zero_iff.mp (by
      nlinarith [mul_nonneg (sq_nonneg (u 4)) hUsq.le, sq_nonneg (u 1)])
    have hu4 : u 4 = 0 := by
      have hm : u 4 ^ 2 * (∫ ξ, U ξ ^ 2 ∂μ) = 0 := by simpa [hu1] using hzero
      exact sq_eq_zero_iff.mp ((mul_eq_zero.mp hm).resolve_right hUsq.ne')
    funext k
    fin_cases k <;> assumption
  · have hu1 : u 1 = 0 := by
      by_contra h; obtain ⟨s,hs⟩ := hu 1 h; rw [step1] at hs; cases hs
    have hu4 : u 4 = 0 := by
      by_contra h; obtain ⟨s,hs⟩ := hu 4 h; rw [step4] at hs; cases hs
    have hsum (ξ : Fin 5 → ℝ) :
        (∑ k, u k * P.encoded.ketIn c ξ k) = u 3 * U ξ := by
      rw [Fin.sum_univ_succ,Fin.sum_univ_four]
      norm_num [hu0,hu1,hu2,hu4,hIn3]
    simp_rw [hsum,mul_pow] at hzero
    change (∫ ξ, u 3 ^ 2 * U ξ ^ 2 ∂μ) = 0 at hzero
    rw [integral_const_mul] at hzero
    have hu3 : u 3 = 0 := sq_eq_zero_iff.mp ((mul_eq_zero.mp hzero).resolve_right hUsq.ne')
    funext k
    fin_cases k <;> assumption

/-- `tanhBackprop` is smooth and not staged; on Rademacher matrices with Gaussian input `x` and `θ = 1 + n^(-1/2)`
    its vectors are within `Õ(n^(-1/2))` of iid ket rows in every tensor `W_q`. -/
theorem nexort_vector_wasserstein_nongaussian_general_witness :
    tanhBackprop.Smooth ∧ ¬ tanhBackprop.Staged ∧
    (∀ h : tanhBackprop.PL, NonDegenerateKets (tanhBackprop.prog h) 5 ((tanhBackprop.hist h).limit 1)) ∧
    ∀ (h : tanhBackprop.PL) (q : ℝ), 1 ≤ q → ∀ ε : ℝ, 0 < ε →
      Tendsto (fun n : ℕ => (n : ℝ≥0∞) ^ ((1 / 2 : ℝ) - ε) * tensorWasserstein q
        ((Measure.infinitePi fun n => drawLaw (rademacherEntries 1) 1 n).map
          fun x => (tanhBackprop.exec (x n) fun _ => 1 + (n : ℝ) ^ (-(1 / 2 : ℝ))).1)
        (Measure.pi fun _ : Fin n => (ketLaw (tanhBackprop.prog h).encoded ((tanhBackprop.hist h).limit 1) 5).map
          fun u j => u (tanhBackprop.col j))) atTop (𝓝 0) := by
  have hS : tanhBackprop.Smooth := ⟨trivial, (Univ.polySmooth_comp_coord Univ.contDiff_tanh
    Univ.iteratedDeriv_tanh_bound (0 : Fin 1)).comp_real
    (((Univ.polySmooth_coord 1).add (Univ.polySmooth_coord 2)).add (Univ.polySmooth_coord 3))⟩
  have hT : ¬ tanhBackprop.Staged := by
    intro h
    dsimp only [tanhBackprop, Nexort.Staged] at h
    have hstop := h.1.2.1
    simp [Nexort.first, Nexort.stop] at hstop
  refine ⟨hS, hT, tanhBackprop_nondegenerate, fun h q hq ε hε => ?_⟩
  obtain ⟨zHat, hk, -⟩ := (nexort_ket_law.{0, 0} (tanhBackprop.prog h) ((tanhBackprop.hist h).limit 1) 5).1
  rw [← Nexort.map_col_ket h hk]
  have hθ := (OTilde.const (ν := fun _ => Measure.infinitePi fun n => drawLaw (rademacherEntries 1) 1 n) 1).width_mul
    (-(1 / 2))
  rw [zero_add] at hθ
  refine nexort_vector_wasserstein_nongaussian_general _ hS (rademacherEntries 1)
    (X := fun n (x : ∀ n, PrimitiveDraw 1 1 n) => x n) (c₀ := 1) (fun n => measurePreserving_eval_infinitePi _ n)
    (fun _ => aemeasurable_const) (lpRootRate_iff.2 (hθ.mono (fun _ => aestronglyMeasurable_const) fun n _ => ?_))
    ((ScalarHistory.ketLimit_iff 1 _ _).2 rfl) (stdPi 5) hk q hq ε hε
  have hr : (fun _ : Fin 1 => 1 + (n : ℝ) ^ (-(1 / 2 : ℝ))) - 1 = fun _ => (n : ℝ) ^ (-(1 / 2 : ℝ)) :=
    funext fun _ => by simp
  rw [hr, pi_norm_const, abs_norm, mul_one, Real.norm_of_nonneg (Real.rpow_nonneg n.cast_nonneg _)]

end TensorEngine.Programs.OuterNG
