/- VarDim programs with random initial scalar registers, almost surely: the claim `vardim_initial_scalars_as`
   (`tensor_engine/claims/vardim_pl.py`) states the theorem, its scope and its differences from TP2 [F:577-636] and
   TP3 [A:366-379]. Proof: clipping costs `D / K` in L¹ uniformly over registers (`classAverage_clip_l1`); P68 (27) on a
   grid of the register ball, the clipped programs' register-Lipschitz bounds and Borel–Cantelli give an a.s. uniform
   clipping error (`clip_error_uniform`); the clipped average is Lipschitz in the registers and converges at `c₀`
   (`classAverage_complete`). -/
import TensorEngine.Proofs.VardimPL.ScalarsClip
import TensorEngine.Proofs.ProgramsModes.VarDimModes
import TensorEngine.Proofs.VardimPL.FeedbackWitness
import TensorEngine.Proofs.Programs.NoRank.ScalarTight

open MeasureTheory Filter Topology Finset
open scoped ENNReal

noncomputable section

namespace TensorEngine.VardimReal

open ProgramsModes (classRows boundedReads)
open Programs.NoRank (gridPt exists_gridPt norm_gridPt_le grid_card_le)

variable {C : Type} [DecidableEq C] {r : ℕ} {S : Spec C} {T : ℕ} {L : ℝ} {p : ℕ}

variable (S) in
/-- With continuous maps, a class average of a continuous test is measurable in the seed. -/
theorem measurable_classAvg {N : C → ℕ}
    (hφ : ∀ k < T, Continuous fun x : (Fin k → ℝ) × (Fin k → ℝ) => S.σ k * S.φ k x.1 x.2)
    (hψ : ∀ b < T, Continuous fun x : (Fin b → ℝ) × (Fin b → ℝ) => S.ψ b x.1 x.2) (cl : C)
    {g : (Fin (T + T) → ℝ) → ℝ} (hg : Continuous g) :
    Measurable fun W => (∑ i : Fin (N cl), g (classRows S T cl N W i)) / N cl := by
  have hrow (i : Fin (N cl)) : Continuous fun W => classRows S T cl N W i := by
    have hm : Continuous fun W : WIdx S N → ℝ => fun b : Fin T => outMoment S N W b :=
      continuous_pi fun b => continuous_outMoment_of N hφ hψ b.isLt
    have hh : Continuous fun W => history S cl (execute S N W T) i := continuous_pi fun t => by
      unfold history
      split_ifs
      · exact continuous_execute_feedback S N hφ hψ T le_rfl t i
      · exact continuous_const
    exact (Fin.continuous_append T T).comp (hm.prodMk hh)
  exact ((continuous_finsetSum _ fun i _ => hg.comp (hrow i)).div_const _).measurable

variable {f : (Fin (T + T) → ℝ) → ℝ} {Lf : ℝ} {pf : ℕ}

/-- The original and the clipped class averages of programs with registers are measurable. -/
theorem measurable_avg_clipAvg (P : FeedbackPLProgram S T L p) (hf : Limits.PseudoLipschitz f Lf pf) (N : C → ℕ)
    (cl : C) (c : Fin r → ℝ) {U : ℝ} (hU : 0 ≤ U) :
    Measurable (fun W => (∑ i : Fin (N cl), f (classRows (S.setScalars c) T cl N W i)) / N cl) ∧
      Measurable (clipAvg S T cl f U c N) := by
  have Pc := P.setScalars c
  have PU := Pc.clipped hU
  refine ⟨measurable_classAvg _ (fun _ h => Pc.continuous_input h) (fun _ h => Pc.continuous_moment h) cl
    hf.continuous, measurable_classAvg _ (fun _ h => PU.continuous_input h) (fun _ h => PU.continuous_moment h) cl
    (hf.continuous.comp (continuous_pi fun j => ?_))⟩
  exact (continuous_const.max (continuous_const.min (continuous_apply j)))

/-- P71 (1.2) uniformly over a feedback family: `P(some read exceeds U) ≤ R ν H / U^q`. -/
theorem boundedReads_compl_case {J : ℕ} {B R₀ : ℝ} (q : ℕ) :
    ∃ H : ℝ, 0 ≤ H ∧ ∀ (z : Programs.ClipMom.FeedbackCase C T J p L B R₀) (U : ℝ), 0 < U →
      law z.spec z.width (boundedReads z.spec T z.width U)ᶜ ≤ ENNReal.ofReal (R₀ * z.floor * H / U ^ q) := by
  obtain ⟨Mv, Ms, hM⟩ := Programs.ClipMom.FeedbackCase.moment_tables (C := C) (T := T) (J := J) (p := p)
    (L := L) (B := B) (R := R₀)
  let H := ∑ k : Fin T, (|Ms k q| + |Mv k q|)
  refine ⟨H, sum_nonneg fun k _ => add_nonneg (abs_nonneg _) (abs_nonneg _), fun z U hU => ?_⟩
  have hφ := fun j (hj : j < T) => z.regular.continuous_input hj
  have hψ := fun b (hb : b < T) => z.regular.continuous_moment hb
  let X (k : Fin T) (W : WIdx z.spec z.width → ℝ) :=
    |outMoment z.spec z.width W k| ^ q + empMoment z.spec z.width W k q
  let Y (W : WIdx z.spec z.width → ℝ) := ∑ k, X k W
  have hx (k : Fin T) (W : WIdx z.spec z.width → ℝ) : 0 ≤ X k W :=
    add_nonneg (pow_nonneg (abs_nonneg _) _) (empMoment_nonneg z.width W k q)
  have hXm (k : Fin T) : Measurable (X k) :=
    ((continuous_outMoment_of z.width hφ hψ k.isLt).abs.pow q).measurable.add
      (measurable_empMoment_of z.width hφ hψ k.isLt q)
  have hYm : Measurable Y := Finset.measurable_sum _ fun k _ => hXm k
  have hmean : ∫⁻ W, ENNReal.ofReal (Y W) ∂law z.spec z.width ≤ ENNReal.ofReal H :=
    lintegral_ofReal_sum_le _ (fun k _ => hXm k) (fun k _ W => hx k W)
      (fun k _ => add_nonneg (abs_nonneg _) (abs_nonneg _)) fun k _ =>
        lintegral_ofReal_add_le ((continuous_outMoment_of z.width hφ hψ k.isLt).abs.pow q).measurable
          (fun W => pow_nonneg (abs_nonneg _) q) (fun W => empMoment_nonneg z.width W k q) (abs_nonneg _)
          (abs_nonneg _) ((hM z k k.isLt q).2.trans (ENNReal.ofReal_le_ofReal (le_abs_self _)))
          ((hM z k k.isLt q).1.trans (ENNReal.ofReal_le_ofReal (le_abs_self _)))
  have hw0 : 0 ≤ R₀ * z.floor :=
    zero_le_one.trans (one_le_mul_of_one_le_of_one_le z.balanced.R_one_le z.balanced.one_le)
  have hsub : (boundedReads z.spec T z.width U)ᶜ ⊆
      {W | ENNReal.ofReal (U ^ q) ≤ ENNReal.ofReal (R₀ * z.floor * Y W)} := fun W hW =>
    ENNReal.ofReal_le_ofReal (ProgramsModes.boundedReads_compl_subset z.balanced hU q hW)
  have hq : 0 < U ^ q := pow_pos hU q
  refine (measure_mono hsub).trans ((meas_ge_le_lintegral_div (hYm.const_mul _).ennreal_ofReal.aemeasurable
    (ENNReal.ofReal_pos.2 hq).ne' ENNReal.ofReal_ne_top).trans ?_)
  rw [ENNReal.ofReal_div_of_pos hq]
  exact ENNReal.div_le_div_right (lintegral_ofReal_mul_le hw0 hmean) _

omit [DecidableEq C] in
/-- P68 (27) around a typical set: if `P(Gᶜ), P(|X| ≥ t) ≤ 1/4` and `X` is `Λ`-Lipschitz on `G`, then
    `P(G, |X| ≥ t + ε) ≤ (k + √2)^{2k} / (ε / Λ)^{2k}`. -/
theorem concentration_of_typical {N : C → ℕ} {X : (WIdx S N → ℝ) → ℝ} {G : Set (WIdx S N → ℝ)} {t ε Λ : ℝ}
    (hε : 0 < ε) (hΛ : 0 < Λ) (hG : law S N Gᶜ ≤ ENNReal.ofReal (1 / 4))
    (hX : law S N {W | t ≤ |X W|} ≤ ENNReal.ofReal (1 / 4))
    (hlip : ∀ W ∈ G, ∀ W' ∈ G, |X W - X W'| ≤ Λ * Real.sqrt (∑ x, (W x - W' x) ^ 2)) (k : ℕ) :
    law S N (G ∩ {W | t + ε ≤ |X W|}) ≤ ENNReal.ofReal ((k + Real.sqrt 2) ^ (2 * k) / (ε / Λ) ^ (2 * k)) := by
  let A := G ∩ {W | |X W| < t}
  have hAc : law S N Aᶜ ≤ ENNReal.ofReal (1 / 2) := by
    have hsub : Aᶜ ⊆ Gᶜ ∪ {W | t ≤ |X W|} := by
      intro W hW
      by_contra h
      simp only [Set.mem_union, Set.mem_compl_iff, Set.mem_ofPred_eq, not_or, not_le] at h
      exact hW ⟨not_not.1 h.1, h.2⟩
    refine (measure_mono hsub).trans ((measure_union_le _ _).trans ((add_le_add hG hX).trans_eq ?_))
    rw [← ENNReal.ofReal_add (by norm_num) (by norm_num)]
    norm_num
  have hA : 1 / 2 ≤ (law S N).real A := by
    have h1 := measureReal_union_le (μ := law S N) A Aᶜ
    rw [Set.union_compl_self, probReal_univ] at h1
    have h2 : (law S N).real Aᶜ ≤ 1 / 2 := by
      exact (ENNReal.toReal_mono ENNReal.ofReal_ne_top hAc).trans_eq (ENNReal.toReal_ofReal (by norm_num))
    linarith
  have hsep (V : WIdx S N → ℝ) (hV : V ∈ G ∩ {W | t + ε ≤ |X W|}) (W : WIdx S N → ℝ) (hW : W ∈ A) :
      ε / Λ ≤ Real.sqrt (∑ i, (V i - W i) ^ 2) := by
    rw [div_le_iff₀ hΛ, mul_comm]
    have hgap : ε ≤ |X V - X W| := by
      have h1 : t + ε ≤ |X V| := hV.2
      have h2 : |X W| < t := hW.2
      linarith [abs_sub_abs_le_abs_sub (X V) (X W)]
    exact hgap.trans (hlip V hV.1 W hW.1)
  rw [← ofReal_measureReal]
  exact ENNReal.ofReal_le_ofReal (ProgramsModes.measureReal_le_of_separated_seeds k (div_pos hε hΛ) hA hsep)

/-- Reads of `S_{c'}` within `U / 2` and a register gap below `U / 2` after the clipped growth make the class average
    at `c` its `U`-clipped one. -/
theorem avg_eq_clipAvg_of_near (P : FeedbackPLProgram S T L p) (R₀ J : ℝ) (hJ : 0 ≤ J) :
    ∃ H : ℝ, 0 ≤ H ∧ ∀ {N : C → ℕ} {ν U : ℝ}, Balanced N R₀ ν → 1 ≤ U → ∀ W ∈ operatorEvent S N J,
      ∀ c c' : Fin r → ℝ, W ∈ boundedReads (S.setScalars c') T N (U / 2) →
        H * U ^ (p * T) * (Real.sqrt ν * ∑ b, |c b - c' b|) ≤ U / 2 → ∀ cl : C,
          (∑ i : Fin (N cl), f (classRows (S.setScalars c) T cl N W i)) / N cl = clipAvg S T cl f U c N W := by
  obtain ⟨H, hH, hgap⟩ := setScalars_clipped_poly P R₀ J hJ (r := r)
  refine ⟨H, hH, fun {N ν U} hB hU W hW c c' hW' hsmall cl => avg_eq_clipAvg (by linarith) c ?_⟩
  have hU0 : 0 ≤ U := by linarith
  have hν : 1 ≤ Real.sqrt ν := Real.one_le_sqrt.2 hB.one_le
  refine boundedReads_of_clipped hU0 fun k => ?_
  obtain ⟨hm, hv⟩ := clipped_read_eq (S.setScalars c') hU0 W (j := k) fun a ha =>
    ⟨((hW' ⟨a, ha.trans k.isLt⟩).1).trans (by linarith),
      fun i => ((hW' ⟨a, ha.trans k.isLt⟩).2 i).trans (by linarith)⟩
  have hg := (hgap hB hU W hW c c' k).trans hsmall
  have hrow := (le_add_of_nonneg_right (mul_nonneg (Real.sqrt_nonneg ν) (abs_nonneg _))).trans hg
  have hmom : |outMoment ((S.setScalars c).clipped U) N W k - outMoment ((S.setScalars c').clipped U) N W k| ≤
      U / 2 := by
    have h := (le_add_of_nonneg_left (norm_nonneg _)).trans hg
    nlinarith [abs_nonneg (outMoment ((S.setScalars c).clipped U) N W k -
      outMoment ((S.setScalars c').clipped U) N W k)]
  have hex (S' : Spec C) (W : WIdx S' N → ℝ) (j : Fin T) (i : Fin (N (S'.outputClass j))) :
      execute S' N W T j i = outVec S' N W j i := by
    simp only [execute_eq_outVec S' W j, Programs.eg, dite_eq_left i.isLt]
  refine ⟨?_, fun i => ?_⟩
  · have h0 := (hW' k).1
    rw [← hm] at h0
    linarith [abs_sub_abs_le_abs_sub (outMoment ((S.setScalars c).clipped U) N W k)
      (outMoment ((S.setScalars c').clipped U) N W k)]
  · have h0 := (hW' k).2 i
    rw [← hv] at h0
    have hi := (abs_le_rowNorm (fun i => execute ((S.setScalars c).clipped U) N W T k i -
      execute ((S.setScalars c').clipped U) N W T k i) i).trans hrow
    beta_reduce at hi
    rw [hex ((S.setScalars c).clipped U) W k i, hex ((S.setScalars c').clipped U) W k i] at hi
    linarith [abs_sub_abs_le_abs_sub (outVec ((S.setScalars c).clipped U) N W k i)
      (outVec ((S.setScalars c').clipped U) N W k i)]

omit [DecidableEq C] in
/-- With `m = x^{4E}`, `x ≥ 1` and `e ≤ E`: `M x^e √(a m) / m ≤ M √a / x`. -/
private theorem scale_sqrt_le {x a M : ℝ} (hx : 1 ≤ x) (ha : 0 < a) (hM : 0 ≤ M) {E e : ℕ} (hE : 1 ≤ E)
    (he : e ≤ E) : M * x ^ e * (Real.sqrt (a * x ^ (4 * E)) / x ^ (4 * E)) ≤ M * Real.sqrt a / x := by
  have hy : x ≤ x ^ E := le_self_pow₀ hx (by omega)
  have hxe : x ^ e ≤ x ^ E := pow_le_pow_right₀ hx he
  have h4 : x ^ (4 * E) = (x ^ E) ^ 4 := by rw [← pow_mul, mul_comm]
  have hs : Real.sqrt (a * (x ^ E) ^ 4) = Real.sqrt a * (x ^ E) ^ 2 := by
    rw [Real.sqrt_mul ha.le, show (x ^ E) ^ 4 = ((x ^ E) ^ 2) ^ 2 by ring, Real.sqrt_sq (by positivity)]
  rw [h4, hs]
  have hy0 : 0 < x ^ E := by linarith
  calc M * x ^ e * (Real.sqrt a * (x ^ E) ^ 2 / (x ^ E) ^ 4)
      ≤ M * x ^ E * (Real.sqrt a * (x ^ E) ^ 2 / (x ^ E) ^ 4) := by gcongr
    _ = M * Real.sqrt a / x ^ E := by field_simp
    _ ≤ _ := div_le_div_of_nonneg_left (by positivity) (by linarith) hy

omit [DecidableEq C] in
/-- With `x ≥ 1` and `e ≤ E`: `M x^e / x^{4E} ≤ M / x`. -/
private theorem scale_le {x M : ℝ} (hx : 1 ≤ x) (hM : 0 ≤ M) {E e : ℕ} (hE : 1 ≤ E) (he : e ≤ E) :
    M * x ^ e / x ^ (4 * E) ≤ M / x := by
  have hx0 : 0 < x := by linarith
  have hxe : x ^ e ≤ x ^ (4 * E - 1) := pow_le_pow_right₀ hx (by omega)
  have h4 : x ^ (4 * E) = x ^ (4 * E - 1) * x := by rw [← pow_succ, Nat.sub_add_cancel (by omega)]
  rw [h4, div_le_div_iff₀ (by positivity) hx0]
  nlinarith [mul_le_mul_of_nonneg_left hxe hM, pow_pos hx0 (4 * E - 1)]

variable [Fintype C] {ρ : C → ℝ} {n : ℕ → C → ℕ}

/-- The step write-up's (5): under any coupling, a.s. eventually and uniformly over registers in a ball, the class
    average is within `D / K` of its `K`-clipped version. -/
theorem clip_error_uniform (P : FeedbackPLProgram S T L p) (hf : Limits.PseudoLipschitz f Lf pf) (cl : C)
    (hρ : ∀ a, 0 < ρ a) (hn : ∀ a, Tendsto (fun m => (n m a : ℝ) / m) atTop (𝓝 (ρ a))) {Rc : ℝ} (hRc : 0 ≤ Rc)
    {Ω : Type*} [MeasurableSpace Ω] (ℙ : Measure Ω) (W : ∀ m, Ω → WIdx S (n m) → ℝ)
    (hW : ∀ m, Measurable (W m)) (hlaw : ∀ m, ℙ.map (W m) = law S (n m)) :
    ∃ D : ℝ, ∀ K : ℝ, 1 ≤ K → ∀ᵐ ω ∂ℙ, ∀ᶠ m in atTop, ∀ c : Fin r → ℝ, ‖c‖ ≤ Rc →
      |(∑ i : Fin (n m cl), f (classRows (S.setScalars c) T cl (n m) (W m ω) i)) / n m cl -
        clipAvg S T cl f K c (n m) (W m ω)| ≤ D / K := by
  obtain ⟨a, R₀, J, ha, hJ, hbal, htail⟩ := ProgramsModes.classReads_localization P hρ hn
  set Rad := Rc + 2
  set Bc := ∑ j ∈ range T, (|S.σ j * S.φ j 0 0| + |S.ψ j 0 0|) + Rad
  obtain ⟨D, hD, hl1⟩ := classAverage_clip_l1 (J := S.M) (B := Bc) (R₀ := R₀) (L := L) (p := p) hf cl
  obtain ⟨Hs, hHs, hseed⟩ := clipAvg_seed_poly P hf cl R₀ J Rad hJ (r := r)
  obtain ⟨Hc, hHc, hscal⟩ := clipAvg_scalars_poly P hf cl R₀ J hJ (r := r)
  obtain ⟨Hn, hHn, hnear⟩ := avg_eq_clipAvg_of_near P R₀ J hJ (r := r) (f := f)
  set E := pf + p * T + 1
  set q := 4 * E * (r + 3) with hq
  set k := 2 * (r + 2)
  obtain ⟨Hq, hHq, hBR⟩ := boundedReads_compl_case (C := C) (T := T) (J := S.M) (p := p) (L := L) (B := Bc)
    (R₀ := R₀) q
  refine ⟨8 * D + 3, fun K hK => ?_⟩
  have hK0 : 0 < K := by linarith
  have hE : 1 ≤ E := by omega
  have hR₀ : 1 ≤ R₀ := hbal.exists.choose_spec.R_one_le
  set t := (8 * D + 1) / K
  set ε := 1 / K
  have hε : 0 < ε := by positivity
  have ht : 0 < t := by positivity
  -- Each register in the enlarged ball gives a member of the feedback family.
  have hl1' {N : C → ℕ} {ν : ℝ} (hB : Balanced N R₀ ν) (c : Fin r → ℝ) (hc : ‖c‖ ≤ Rad) (U : ℝ) (hU : 1 ≤ U) :
      ∫⁻ V, ENNReal.ofReal |(∑ i : Fin (N cl), f (classRows (S.setScalars c) T cl N V i)) / N cl -
        clipAvg S T cl f U c N V| ∂law S N ≤ ENNReal.ofReal (D / U) :=
    hl1 ⟨S.setScalars c, N, ν, hB, le_rfl, P.setScalars c, setScalars_bias hc⟩ U hU
  have hBR' {N : C → ℕ} {ν : ℝ} (hB : Balanced N R₀ ν) (c : Fin r → ℝ) (hc : ‖c‖ ≤ Rad) (U : ℝ) (hU : 0 < U) :
      law S N (boundedReads (S.setScalars c) T N U)ᶜ ≤ ENNReal.ofReal (R₀ * ν * Hq / U ^ q) :=
    hBR ⟨S.setScalars c, N, ν, hB, le_rfl, P.setScalars c, setScalars_bias hc⟩ U hU
  -- Markov: the gap of two clipped averages exceeds `t` with probability at most `1/4`.
  have hmarkov {N : C → ℕ} {ν : ℝ} (hB : Balanced N R₀ ν) (c : Fin r → ℝ) (hc : ‖c‖ ≤ Rad) {U : ℝ}
      (hKU : K ≤ U) : law S N {V | t ≤ |clipAvg S T cl f U c N V - clipAvg S T cl f K c N V|} ≤
        ENNReal.ofReal (1 / 4) := by
    have hU : 1 ≤ U := hK.trans hKU
    obtain ⟨hA, hAU⟩ := measurable_avg_clipAvg P hf N cl c (zero_le_one.trans hU)
    have hAK := (measurable_avg_clipAvg P hf N cl c hK0.le).2
    let A := fun V : WIdx S N → ℝ => (∑ i : Fin (N cl), f (classRows (S.setScalars c) T cl N V i)) / N cl
    have h1 : ∫⁻ V, ENNReal.ofReal (|A V - clipAvg S T cl f U c N V| + |A V - clipAvg S T cl f K c N V|)
        ∂law S N ≤ ENNReal.ofReal (D / U + D / K) :=
      lintegral_ofReal_add_le (hA.sub hAU).abs (fun _ => abs_nonneg _) (fun _ => abs_nonneg _) (by positivity)
        (by positivity) (hl1' hB c hc U hU) (hl1' hB c hc K hK)
    have h2 : ∫⁻ V, ENNReal.ofReal |clipAvg S T cl f U c N V - clipAvg S T cl f K c N V| ∂law S N ≤
        ENNReal.ofReal (2 * D / K) := by
      refine (lintegral_mono fun V => ENNReal.ofReal_le_ofReal ?_).trans (h1.trans (ENNReal.ofReal_le_ofReal ?_))
      · rw [abs_sub_comm (A V)]
        exact abs_sub_le _ _ _
      · rw [two_mul, add_div]
        exact add_le_add (div_le_div_of_nonneg_left hD hK0 hKU) le_rfl
    have hsub : {V | t ≤ |clipAvg S T cl f U c N V - clipAvg S T cl f K c N V|} ⊆
        {V | ENNReal.ofReal t ≤ ENNReal.ofReal |clipAvg S T cl f U c N V - clipAvg S T cl f K c N V|} :=
      fun V hV => ENNReal.ofReal_le_ofReal hV
    refine (measure_mono hsub).trans ((meas_ge_le_lintegral_div (hAU.sub hAK).abs.ennreal_ofReal.aemeasurable
      (ENNReal.ofReal_pos.2 ht).ne' ENNReal.ofReal_ne_top).trans ?_)
    refine (ENNReal.div_le_div_right h2 _).trans ?_
    rw [← ENNReal.ofReal_div_of_pos ht]
    refine ENNReal.ofReal_le_ofReal ?_
    rw [div_le_iff₀ ht]
    calc 2 * D / K ≤ (2 * D + 1 / 4) / K := div_le_div_of_nonneg_right (by linarith) hK0.le
      _ = 1 / 4 * ((8 * D + 1) / K) := by ring
  -- The cutoff `s_m = m^{1/(4E)}`, with `s_m^{4E} = m`.
  let s (m : ℕ) : ℝ := (m : ℝ) ^ (1 / ((4 * E : ℕ) : ℝ))
  have hs4 (m : ℕ) : s m ^ (4 * E) = m := by
    rw [← Real.rpow_mul_natCast (Nat.cast_nonneg m), one_div_mul_cancel (by positivity), Real.rpow_one]
  have hstend : Tendsto s atTop atTop :=
    (tendsto_rpow_atTop (by positivity)).comp tendsto_natCast_atTop_atTop
  let op (m : ℕ) := operatorEvent S (n m) J
  let X (m : ℕ) (c : Fin r → ℝ) (V : WIdx S (n m) → ℝ) :=
    clipAvg S T cl f (s m) c (n m) V - clipAvg S T cl f K c (n m) V
  let Bad (m : ℕ) : Set (WIdx S (n m) → ℝ) := (op m)ᶜ ∪ ⋃ z : Fin r → Fin (2 * ⌈(m : ℝ) * Rc⌉₊ + 1),
    ((boundedReads (S.setScalars (gridPt m Rc z)) T (n m) (s m / 2))ᶜ ∪
      (op m ∩ {V | t + ε ≤ |X m (gridPt m Rc z) V|}))
  have hop : Rate.InvSqRate fun m => law S (n m) (op m)ᶜ :=
    Rate.rateIdeal_invSqRate.mono (fun m => measure_mono (Set.compl_subset_compl.2 Set.inter_subset_left))
      (htail 1 one_pos)
  have hop4 : ∀ᶠ m in atTop, law S (n m) (op m)ᶜ ≤ ENNReal.ofReal (1 / 4) :=
    (Rate.rateIdeal_invSqRate.null hop).eventually (Iic_mem_nhds (ENNReal.ofReal_pos.2 (by norm_num)))
  set C₂ := (k + Real.sqrt 2) ^ (2 * k) * (K * (2 * Hs + 1)) ^ (2 * k) / a ^ k
  set y := R₀ * a * Hq * 2 ^ q + C₂
  have hy0 : 0 ≤ y := by positivity
  -- Each grid point's two bad events have mass `O(m^{-(r+2)})`.
  have hpt : ∀ᶠ m : ℕ in atTop, ∀ z : Fin r → Fin (2 * ⌈(m : ℝ) * Rc⌉₊ + 1),
      law S (n m) ((boundedReads (S.setScalars (gridPt m Rc z)) T (n m) (s m / 2))ᶜ ∪
        (op m ∩ {V | t + ε ≤ |X m (gridPt m Rc z) V|})) ≤ ENNReal.ofReal (y / (m : ℝ) ^ (r + 2)) := by
    filter_upwards [hbal, hop4, hstend.eventually_ge_atTop K, eventually_ge_atTop 1] with m hB hop4 hKs hm1 z
    have hs1 : 1 ≤ s m := hK.trans hKs
    have hs0 : 0 < s m := by linarith
    have hcz := norm_gridPt_le hm1 hRc z
    set cz := gridPt m Rc z
    have hm0 : (0 : ℝ) < m := by exact_mod_cast hm1
    have hsq : Real.sqrt (a * m) = Real.sqrt a * s m ^ (2 * E) := by
      rw [← hs4 m, Real.sqrt_mul ha.le, show 4 * E = 2 * E * 2 by ring, pow_mul, Real.sqrt_sq (by positivity)]
    have hν : 0 < Real.sqrt (a * m) := Real.sqrt_pos.2 (by positivity)
    set Λ := (2 * Hs + 1) * s m ^ E / Real.sqrt (a * m) with hΛdef
    have hΛ : 0 < Λ := by positivity
    have hlip : ∀ V ∈ op m, ∀ V' ∈ op m, |X m cz V - X m cz V'| ≤ Λ * Real.sqrt (∑ x, (V x - V' x) ^ 2) := by
      intro V hV V' hV'
      have h1 := hseed hB hs1 V hV V' hV' cz hcz
      have h2 := hseed hB hK V hV V' hV' cz hcz
      have hpow1 : s m ^ (pf + p * T) ≤ s m ^ E := pow_le_pow_right₀ hs1 (by omega)
      have hpow2 : K ^ (pf + p * T) ≤ s m ^ E := (pow_le_pow_left₀ hK0.le hKs _).trans hpow1
      have hd := Real.sqrt_nonneg (∑ x, (V x - V' x) ^ 2)
      have hX : X m cz V - X m cz V' = (clipAvg S T cl f (s m) cz (n m) V - clipAvg S T cl f (s m) cz (n m) V') -
          (clipAvg S T cl f K cz (n m) V - clipAvg S T cl f K cz (n m) V') := by
        simp only [X]
        ring
      rw [hX]
      calc _ ≤ |clipAvg S T cl f (s m) cz (n m) V - clipAvg S T cl f (s m) cz (n m) V'| +
            |clipAvg S T cl f K cz (n m) V - clipAvg S T cl f K cz (n m) V'| := abs_sub _ _
        _ ≤ Hs * s m ^ (pf + p * T) / Real.sqrt (a * m) * Real.sqrt (∑ x, (V x - V' x) ^ 2) +
            Hs * K ^ (pf + p * T) / Real.sqrt (a * m) * Real.sqrt (∑ x, (V x - V' x) ^ 2) := add_le_add h1 h2
        _ ≤ Hs * s m ^ E / Real.sqrt (a * m) * Real.sqrt (∑ x, (V x - V' x) ^ 2) +
            Hs * s m ^ E / Real.sqrt (a * m) * Real.sqrt (∑ x, (V x - V' x) ^ 2) := by gcongr
        _ = 2 * Hs * s m ^ E / Real.sqrt (a * m) * Real.sqrt (∑ x, (V x - V' x) ^ 2) := by ring
        _ ≤ _ := by
            rw [hΛdef]
            gcongr
            linarith
    have hconc := concentration_of_typical (X := X m cz) hε hΛ hop4 (hmarkov hB cz hcz hKs) hlip k
    have hbr := hBR' hB cz hcz (s m / 2) (by positivity)
    have e1 : R₀ * (a * m) * Hq / (s m / 2) ^ q = R₀ * a * Hq * 2 ^ q / (m : ℝ) ^ (r + 2) := by
      rw [← hs4 m, div_pow, hq]
      field_simp
      ring
    have hratio : ε / Λ = Real.sqrt a * s m ^ E / (K * (2 * Hs + 1)) := by
      simp only [ε, Λ]
      rw [hsq]
      field_simp
      ring
    have e2 : (k + Real.sqrt 2) ^ (2 * k) / (ε / Λ) ^ (2 * k) = C₂ / (m : ℝ) ^ (r + 2) := by
      rw [hratio, div_pow, mul_pow, pow_mul (Real.sqrt a), Real.sq_sqrt ha.le, ← hs4 m]
      simp only [C₂, k]
      field_simp
      ring
    refine (measure_union_le _ _).trans ((add_le_add hbr hconc).trans_eq ?_)
    rw [e1, e2, ← ENNReal.ofReal_add (by positivity) (by positivity), ← add_div]
  have hbad : ∀ᶠ m in atTop,
      law S (n m) (Bad m) ≤ law S (n m) (op m)ᶜ + ENNReal.ofReal ((2 * Rc + 3) ^ r * y / (m : ℝ) ^ 2) := by
    filter_upwards [hpt, eventually_ge_atTop 1] with m hm hm1
    have hm0 : (0 : ℝ) < m := by exact_mod_cast hm1
    refine (measure_union_le _ _).trans (add_le_add le_rfl ((measure_iUnion_fintype_le _ _).trans
      ((sum_le_sum fun z _ => hm z).trans ?_)))
    rw [sum_const, card_univ, nsmul_eq_mul, Fintype.card_fun, Fintype.card_fin, Fintype.card_fin,
      ← ENNReal.ofReal_natCast, ← ENNReal.ofReal_mul (Nat.cast_nonneg _)]
    refine ENNReal.ofReal_le_ofReal ?_
    have hg := grid_card_le hm1 hRc (r := r) (div_nonneg hy0 hm0.le)
    calc _ = (((2 * ⌈(m : ℝ) * Rc⌉₊ + 1 : ℕ) : ℝ)) ^ r * (y / m / (m : ℝ) ^ (r + 1)) := by
          push_cast
          rw [div_div, ← pow_succ']
      _ ≤ _ := hg
      _ = _ := by
          rw [mul_div_assoc', div_div, ← sq]
  have hsum : ∑' m, law S (n m) (Bad m) ≠ ∞ :=
    Rate.invSq_summable (fun _ => prob_le_one) (Rate.rateIdeal_invSqRate.mono_eventually (fun _ => prob_le_one)
      hbad (Rate.rateIdeal_invSqRate.add hop ⟨ENNReal.ofReal ((2 * Rc + 3) ^ r * y), ENNReal.ofReal_ne_top,
        fun m hm => (Rate.ofReal_div_sq _ (Nat.one_le_iff_ne_zero.1 hm)).le⟩))
  -- The cutoffs are small against `√m` and `m` eventually.
  have hd2 : ∀ᶠ m in atTop, Hn * s m ^ (p * T) * (Real.sqrt (a * m) * (r / m)) ≤ 1 / 2 := by
    filter_upwards [hstend.eventually_ge_atTop (max 1 (2 * (Hn * r * Real.sqrt a) + 1))] with m hsm
    have hx1 : 1 ≤ s m := (le_max_left _ _).trans hsm
    have hb := (le_max_right _ _).trans hsm
    rw [← hs4 m]
    calc _ = Hn * r * s m ^ (p * T) * (Real.sqrt (a * s m ^ (4 * E)) / s m ^ (4 * E)) := by ring
      _ ≤ Hn * r * Real.sqrt a / s m := scale_sqrt_le hx1 ha (by positivity) hE (by omega)
      _ ≤ 1 / 2 := by
          rw [div_le_iff₀ (by linarith)]
          nlinarith
  have hd3 : ∀ᶠ m in atTop, Hc * s m ^ (pf + p * T) * (r / m) + Hc * K ^ (pf + p * T) * (r / m) ≤ ε := by
    filter_upwards [hstend.eventually_ge_atTop (max K (2 * Hc * r * K + 1))] with m hsm
    have hKs : K ≤ s m := (le_max_left _ _).trans hsm
    have hx1 : 1 ≤ s m := hK.trans hKs
    have hb := (le_max_right _ _).trans hsm
    have hpow : K ^ (pf + p * T) ≤ s m ^ (pf + p * T) := pow_le_pow_left₀ hK0.le hKs _
    rw [← hs4 m]
    calc _ ≤ 2 * Hc * r * s m ^ (pf + p * T) / s m ^ (4 * E) := by
          rw [mul_div_assoc', mul_div_assoc', ← add_div]
          gcongr
          nlinarith [mul_le_mul_of_nonneg_left hpow (show 0 ≤ Hc * r by positivity)]
      _ ≤ 2 * Hc * r / s m := scale_le hx1 (by positivity) hE (by omega)
      _ ≤ ε := by
          rw [div_le_div_iff₀ (by linarith) hK0]
          nlinarith
  filter_upwards [ProgramsAS.ae_eventually_of_summable hsum ℙ W hW hlaw] with ω hω
  filter_upwards [hω, hbal, eventually_ge_atTop 1, hstend.eventually_ge_atTop K, hd2, hd3] with
    m hm hB hm1 hKs hd2 hd3 c hc
  obtain ⟨z, hz⟩ := exists_gridPt hm1 hc
  have hcz := norm_gridPt_le hm1 hRc z
  set cz := gridPt m Rc z
  have hs1 : 1 ≤ s m := hK.trans hKs
  have hWop : W m ω ∈ op m := by
    by_contra h
    exact hm (Or.inl h)
  have hWz : W m ω ∉ (boundedReads (S.setScalars cz) T (n m) (s m / 2))ᶜ ∪
      (op m ∩ {V | t + ε ≤ |X m cz V|}) := fun h => hm (Or.inr (Set.mem_iUnion.2 ⟨z, h⟩))
  have hBRz : W m ω ∈ boundedReads (S.setScalars cz) T (n m) (s m / 2) := by
    by_contra h
    exact hWz (Or.inl h)
  have hXz : |clipAvg S T cl f (s m) cz (n m) (W m ω) - clipAvg S T cl f K cz (n m) (W m ω)| < t + ε := by
    by_contra h
    exact hWz (Or.inr ⟨hWop, not_lt.1 h⟩)
  have hsc : ∑ b, |c b - cz b| ≤ r / m := by
    have hb (b : Fin r) : |c b - cz b| ≤ 1 / m := by
      simpa only [Pi.sub_apply, Real.norm_eq_abs] using (norm_le_pi_norm (c - cz) b).trans hz
    calc _ ≤ ∑ _b : Fin r, 1 / (m : ℝ) := sum_le_sum fun b _ => hb b
      _ = r / m := by
          rw [sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul]
          ring
  have hcond : Hn * s m ^ (p * T) * (Real.sqrt (a * m) * ∑ b, |c b - cz b|) ≤ s m / 2 :=
    (mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left hsc (Real.sqrt_nonneg _)) (by positivity)).trans
      (hd2.trans (by linarith))
  rw [hnear hB hs1 (W m ω) hWop c cz hBRz hcond cl]
  have h1 := hscal hB hs1 (W m ω) hWop c cz
  have h2 := hscal hB hK (W m ω) hWop c cz
  have h12 := (add_le_add (h1.trans (mul_le_mul_of_nonneg_left hsc (by positivity)))
    (h2.trans (mul_le_mul_of_nonneg_left hsc (by positivity)))).trans hd3
  have key := abs_add_three (clipAvg S T cl f (s m) cz (n m) (W m ω) - clipAvg S T cl f K cz (n m) (W m ω))
    (clipAvg S T cl f (s m) c (n m) (W m ω) - clipAvg S T cl f (s m) cz (n m) (W m ω))
    (clipAvg S T cl f K cz (n m) (W m ω) - clipAvg S T cl f K c (n m) (W m ω))
  rw [abs_sub_comm (clipAvg S T cl f K cz (n m) (W m ω))] at key
  calc _ = |(clipAvg S T cl f (s m) cz (n m) (W m ω) - clipAvg S T cl f K cz (n m) (W m ω)) +
        (clipAvg S T cl f (s m) c (n m) (W m ω) - clipAvg S T cl f (s m) cz (n m) (W m ω)) +
        (clipAvg S T cl f K cz (n m) (W m ω) - clipAvg S T cl f K c (n m) (W m ω))| := congrArg abs (by ring)
    _ ≤ t + ε + ε := by linarith
    _ = (8 * D + 3) / K := by ring

open ProgramsModes (classRowModel) in
/-- **VarDim random initial scalars** (TP2 [F:577-636] under `assm:netsorplusScalarLimit` [F:298-301]; TP3
    [A:366-379]): under any coupling, for registers `θ_m → c₀` a.s. with no measurability, every pseudo-Lipschitz
    class average of `S.setScalars θ_m` converges a.s. to its limit for the program frozen at `c₀`. -/
theorem classAverage_random_scalars (P : FeedbackPLProgram S T L p) (hρ : ∀ a, 0 < ρ a)
    (hn : ∀ a, Tendsto (fun m => (n m a : ℝ) / m) atTop (𝓝 (ρ a))) (c₀ : Fin r → ℝ) {Ω : Type*}
    [MeasurableSpace Ω] (ℙ : Measure Ω) (W : ∀ m, Ω → WIdx S (n m) → ℝ) (hW : ∀ m, Measurable (W m))
    (hlaw : ∀ m, ℙ.map (W m) = law S (n m)) (θ : ℕ → Ω → Fin r → ℝ)
    (hθ : ∀ᵐ ω ∂ℙ, Tendsto (fun m => θ m ω) atTop (𝓝 c₀)) (cl : C) (hf : Limits.PseudoLipschitz f Lf pf) :
    ∀ᵐ ω ∂ℙ, Tendsto (fun m => (classRowModel (S.setScalars (θ m ω)) T cl ρ n).average f m (W m ω)) atTop
      (𝓝 ((classRowModel (S.setScalars c₀) T cl ρ n).expectation f)) := by
  obtain ⟨a, R₀, J, ha, hJ, hbal, htail⟩ := ProgramsModes.classReads_localization P hρ hn
  obtain ⟨D, hunif⟩ := clip_error_uniform P hf cl hρ hn (Rc := ‖c₀‖ + 1) (by positivity) ℙ W hW hlaw (r := r)
  obtain ⟨Hc, hHc, hscal⟩ := clipAvg_scalars_poly P hf cl R₀ J hJ (r := r)
  set E₀ := (classRowModel (S.setScalars c₀) T cl ρ n).expectation f
  have hop : ∀ᵐ ω ∂ℙ, ∀ᶠ m in atTop, W m ω ∉ (operatorEvent S (n m) J)ᶜ :=
    ProgramsAS.ae_eventually_of_summable (Rate.invSq_summable (fun _ => prob_le_one)
      (Rate.rateIdeal_invSqRate.mono (fun m => measure_mono (Set.compl_subset_compl.2 Set.inter_subset_left))
        (htail 1 one_pos))) ℙ W hW hlaw
  have hc0 : ∀ᵐ ω ∂ℙ, Tendsto (fun m => (∑ i : Fin (n m cl), f (classRows (S.setScalars c₀) T cl (n m) (W m ω) i)) /
      n m cl) atTop (𝓝 E₀) :=
    ProgramsAS.ae_tendsto_of_summable (fun ε hε => Rate.invSq_summable (fun m => by
      have := (classRowModel (S.setScalars c₀) T cl ρ n).law_prob m
      exact prob_le_one)
      (ProgramsModes.classAverage_complete (P.setScalars c₀) hρ hn cl f Lf pf hf ε hε)) ℙ W hW hlaw
  have hK : ∀ᵐ ω ∂ℙ, ∀ K : ℕ, ∀ᶠ m in atTop, ∀ c : Fin r → ℝ, ‖c‖ ≤ ‖c₀‖ + 1 →
      |(∑ i : Fin (n m cl), f (classRows (S.setScalars c) T cl (n m) (W m ω) i)) / n m cl -
        clipAvg S T cl f (K + 1) c (n m) (W m ω)| ≤ D / (K + 1) :=
    ae_all_iff.2 fun K => hunif (K + 1) (by linarith [K.cast_nonneg (α := ℝ)])
  filter_upwards [hθ, hop, hc0, hK] with ω hθω hopω hc0ω hKω
  refine Metric.tendsto_nhds.2 fun η hη => ?_
  obtain ⟨K, hKη⟩ := exists_nat_gt (8 * D / η)
  have hK1 : 1 ≤ (K : ℝ) + 1 := by linarith [K.cast_nonneg (α := ℝ)]
  have hDK : D / ((K : ℝ) + 1) < η / 8 := by
    rw [div_lt_iff₀ (by linarith)]
    have := (div_lt_iff₀ hη).1 (hKη.trans (by linarith : (K : ℝ) < ((K : ℝ) + 1)))
    linarith
  set M := Hc * ((K : ℝ) + 1) ^ (pf + p * T) * r + 1
  have hM : 0 < M := by positivity
  set δ := min 1 (η / (8 * M))
  have hδ : 0 < δ := lt_min one_pos (by positivity)
  filter_upwards [hopω, Metric.tendsto_nhds.1 hc0ω (η / 8) (by positivity), hKω K,
    Metric.tendsto_nhds.1 hθω δ hδ, hbal] with m hWop hc0m hKm hθm hB
  have hWop' : W m ω ∈ operatorEvent S (n m) J := not_not.1 hWop
  rw [dist_eq_norm] at hθm
  have hθn : ‖θ m ω‖ ≤ ‖c₀‖ + 1 := by
    have := norm_le_norm_add_norm_sub' (θ m ω) c₀
    linarith [min_le_left 1 (η / (8 * M))]
  have hsum : ∑ b, |θ m ω b - c₀ b| ≤ r * δ := by
    have hb (b : Fin r) : |θ m ω b - c₀ b| ≤ δ := by
      simpa only [Pi.sub_apply, Real.norm_eq_abs] using (norm_le_pi_norm (θ m ω - c₀) b).trans hθm.le
    calc _ ≤ ∑ _b : Fin r, δ := sum_le_sum fun b _ => hb b
      _ = r * δ := by rw [sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul]
  have h1 := hKm (θ m ω) hθn
  have h3 := hKm c₀ (by linarith)
  have h2 := hscal hB hK1 (W m ω) hWop' (θ m ω) c₀
  have h2' : Hc * ((K : ℝ) + 1) ^ (pf + p * T) * ∑ b, |θ m ω b - c₀ b| ≤ η / 8 := by
    calc _ ≤ Hc * ((K : ℝ) + 1) ^ (pf + p * T) * (r * δ) := mul_le_mul_of_nonneg_left hsum (by positivity)
      _ ≤ M * δ := by nlinarith
      _ ≤ M * (η / (8 * M)) := mul_le_mul_of_nonneg_left (min_le_right _ _) hM.le
      _ = η / 8 := by field_simp
  rw [Real.dist_eq] at hc0m ⊢
  change |(∑ i : Fin (n m cl), f (classRows (S.setScalars (θ m ω)) T cl (n m) (W m ω) i)) / n m cl - E₀| < η
  have key := abs_sub_le ((∑ i : Fin (n m cl), f (classRows (S.setScalars (θ m ω)) T cl (n m) (W m ω) i)) / n m cl)
    (clipAvg S T cl f ((K : ℝ) + 1) (θ m ω) (n m) (W m ω)) E₀
  have key2 := abs_sub_le (clipAvg S T cl f ((K : ℝ) + 1) (θ m ω) (n m) (W m ω))
    (clipAvg S T cl f ((K : ℝ) + 1) c₀ (n m) (W m ω)) E₀
  have key3 := abs_sub_le (clipAvg S T cl f ((K : ℝ) + 1) c₀ (n m) (W m ω))
    ((∑ i : Fin (n m cl), f (classRows (S.setScalars c₀) T cl (n m) (W m ω) i)) / n m cl) E₀
  rw [abs_sub_comm (clipAvg S T cl f ((K : ℝ) + 1) c₀ (n m) (W m ω))
    ((∑ i : Fin (n m cl), f (classRows (S.setScalars c₀) T cl (n m) (W m ω) i)) / n m cl)] at key3
  linarith

open ProgramsModes (classRowModel) in
/-- The registers' moments: a.s. every moment of `S.setScalars θ_m` converges to its value frozen at `c₀`. -/
theorem moment_random_scalars (P : FeedbackPLProgram S T L p) (hρ : ∀ a, 0 < ρ a)
    (hn : ∀ a, Tendsto (fun m => (n m a : ℝ) / m) atTop (𝓝 (ρ a))) (c₀ : Fin r → ℝ) {Ω : Type*}
    [MeasurableSpace Ω] (ℙ : Measure Ω) (W : ∀ m, Ω → WIdx S (n m) → ℝ) (hW : ∀ m, Measurable (W m))
    (hlaw : ∀ m, ℙ.map (W m) = law S (n m)) (θ : ℕ → Ω → Fin r → ℝ)
    (hθ : ∀ᵐ ω ∂ℙ, Tendsto (fun m => θ m ω) atTop (𝓝 c₀)) :
    ∀ᵐ ω ∂ℙ, ∀ b : Fin T, Tendsto (fun m => outMoment (S.setScalars (θ m ω)) (n m) (W m ω) b) atTop
      (𝓝 ((S.setScalars c₀).alpha ρ b)) := by
  obtain ⟨a, R₀, J, ha, hJ, hbal, htail⟩ := ProgramsModes.classReads_localization P hρ hn
  let cl := S.momentClass 0
  refine ae_all_iff.2 fun b => ?_
  filter_upwards [classAverage_random_scalars P hρ hn c₀ ℙ W hW hlaw θ hθ cl
    (Programs.pseudoLipschitz_coord (Fin.castAdd T b))] with ω hω
  have he : (classRowModel (S.setScalars c₀) T cl ρ n).expectation (fun u => u (Fin.castAdd T b)) =
      (S.setScalars c₀).alpha ρ b := by
    change ∫ h, Fin.append (fun j : Fin T => (S.setScalars c₀).alpha ρ j) _ (Fin.castAdd T b) ∂_ = _
    have := (classRowModel (S.setScalars c₀) T cl ρ n).noise_prob
    simp only [Fin.append_left, integral_const, probReal_univ, one_smul]
  rw [he] at hω
  refine (tendsto_congr' ?_).1 hω
  filter_upwards [hbal] with m hB
  have hn0 : (n m cl : ℝ) ≠ 0 := by exact_mod_cast (hB.pos cl).ne'
  change (∑ i : Fin (n m cl), Fin.append (fun b : Fin T => outMoment (S.setScalars (θ m ω)) (n m) (W m ω) b)
    (history (S.setScalars (θ m ω)) cl (execute (S.setScalars (θ m ω)) (n m) (W m ω) T) i) (Fin.castAdd T b)) /
      n m cl = _
  simp only [Fin.append_left, sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul]
  field_simp

open ProgramsModes (classRowModel) in
/-- The headline on the RMSNorm-type witness: its registers are `μ₀, μ₁` and instruction 2 reads `μ₁`; widths `n = m`,
    the independent coupling, and registers moved by `1 / (m + 1)` on an arbitrary, possibly non-measurable, set. -/
theorem rmsSpec_random_scalars (c₀ : Fin 2 → ℝ) (A : Set (∀ m : ℕ, WIdx rmsSpec (fun _ => m) → ℝ))
    {f : (Fin (3 + 3) → ℝ) → ℝ} {Lf : ℝ} {pf : ℕ} (hf : Limits.PseudoLipschitz f Lf pf) :
    (∀ (c : Fin 2 → ℝ) μ u, (rmsSpec.setScalars c).ψ 1 μ u = c 1) ∧
      rmsSpec.φ 2 (fun _ => 0) (fun _ => 1) ≠ rmsSpec.φ 2 (fun _ => 3) (fun _ => 1) ∧
      ∀ᵐ ω ∂Measure.infinitePi fun m : ℕ => law rmsSpec fun _ => m, Tendsto (fun m : ℕ =>
        (classRowModel (rmsSpec.setScalars fun b => c₀ b + A.indicator (fun _ => (1 : ℝ)) ω / (m + 1)) 3 ()
          (fun _ => 1) fun m _ => m).average f m (ω m)) atTop
        (𝓝 ((classRowModel (rmsSpec.setScalars c₀) 3 () (fun _ => 1) fun m _ => m).expectation f)) := by
  refine ⟨fun c μ u => rfl, rmsSpec_reads_moment, ?_⟩
  have hn : ∀ a : Unit, Tendsto (fun m : ℕ => (((fun m _ => m : ℕ → Unit → ℕ) m a : ℕ) : ℝ) / m) atTop (𝓝 1) :=
    fun _ => tendsto_const_nhds.congr' ((eventually_ne_atTop 0).mono fun m hm =>
      (div_self (Nat.cast_ne_zero.2 hm)).symm)
  refine classAverage_random_scalars rmsSpec_feedback (fun _ => one_pos) hn c₀ _
    (fun m (ω : ∀ m : ℕ, WIdx rmsSpec (fun _ => m) → ℝ) => ω m)
    (fun m => measurable_pi_apply m) (fun m => Measure.infinitePi_map_eval _ m) _
    (ae_of_all _ fun ω => tendsto_pi_nhds.2 fun b => ?_) () hf
  have h := tendsto_const_nhds (x := c₀ b) |>.add
    (tendsto_one_div_add_atTop_nhds_zero_nat.const_mul (A.indicator (fun _ => (1 : ℝ)) ω))
  rw [mul_zero, add_zero] at h
  exact h.congr fun m => by rw [mul_one_div]

end TensorEngine.VardimReal
