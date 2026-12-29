/- VarDim programs with random initial scalar registers, with no initial vectors; the `vardim_initial_scalars_*`
   claims add them (`BPLikePlus/VarDimScalars.lean`). Proof: clipping costs `D / K` in L¹
   uniformly over registers (`classAverage_clip_l1`); Gaussian concentration around a typical set
   (`concentration_of_typical`) on a grid of the register ball, the clipped programs' register-Lipschitz bounds give a
   clipping error uniform over registers off an event of mass
   `O((min N)⁻ˢ)` on balanced boxes (`clip_error_box`); the clipped average is Lipschitz in the registers and tracks
   the moving limit at `c₀` (`scalars_balanced_rate`). Borel–Cantelli on these outer bad events needs no
   measurability of the registers (`ae_tendsto_of_register_tails`). -/
import TensorEngine.Proofs.Programs.NoRank.ScalarTight
import TensorEngine.Proofs.VardimPL.ScalarsClip
import TensorEngine.Proofs.VardimRate.BalancedTracking

open MeasureTheory Filter Topology Finset
open scoped ENNReal

noncomputable section

namespace TensorEngine.VardimReal

open ProgramsModes (classAverage classRows boundedReads)
open VardimRate (minimumRatios)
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

/-- The uniform scalar moments, uniformly over a feedback family: `P(some read exceeds U) ≤ R ν H / U^q`. -/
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
/-- Gaussian concentration around a typical set: if `P(Gᶜ), P(|X| ≥ t) ≤ 1/4` and `X` is `Λ`-Lipschitz on `G`, then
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
/-- With `x ≥ 1` and `e ≤ E`: `M x^e √(x^{4E}) / x^{4E} ≤ M / x`. -/
private theorem scale_sqrt_le {x M : ℝ} (hx : 1 ≤ x) (hM : 0 ≤ M) {E e : ℕ} (hE : 1 ≤ E) (he : e ≤ E) :
    M * x ^ e * (Real.sqrt (x ^ (4 * E)) / x ^ (4 * E)) ≤ M / x := by
  have hy : x ≤ x ^ E := le_self_pow₀ hx (by omega)
  have hxe : x ^ e ≤ x ^ E := pow_le_pow_right₀ hx he
  have h4 : x ^ (4 * E) = ((x ^ E) ^ 2) ^ 2 := by rw [← pow_mul, ← pow_mul, show E * (2 * 2) = 4 * E by ring]
  rw [h4, Real.sqrt_sq (by positivity)]
  have hy0 : 0 < x ^ E := by linarith
  calc M * x ^ e * ((x ^ E) ^ 2 / ((x ^ E) ^ 2) ^ 2)
      ≤ M * x ^ E * ((x ^ E) ^ 2 / ((x ^ E) ^ 2) ^ 2) := by gcongr
    _ = M / x ^ E := by field_simp
    _ ≤ _ := div_le_div_of_nonneg_left hM (by linarith) hy

omit [DecidableEq C] in
/-- With `x ≥ 1` and `e ≤ E`: `M x^e / x^{4E} ≤ M / x`. -/
private theorem scale_le {x M : ℝ} (hx : 1 ≤ x) (hM : 0 ≤ M) {E e : ℕ} (hE : 1 ≤ E) (he : e ≤ E) :
    M * x ^ e / x ^ (4 * E) ≤ M / x := by
  have hx0 : 0 < x := by linarith
  have hxe : x ^ e ≤ x ^ (4 * E - 1) := pow_le_pow_right₀ hx (by omega)
  have h4 : x ^ (4 * E) = x ^ (4 * E - 1) * x := by rw [← pow_succ, Nat.sub_add_cancel (by omega)]
  rw [h4, div_le_div_iff₀ (by positivity) hx0]
  nlinarith [mul_le_mul_of_nonneg_left hxe hM, pow_pos hx0 (4 * E - 1)]

variable [Fintype C] [Nonempty C]

/-- The step write-up's (5) on a balanced box: at every order `s`, outside an event of mass `O((min N)⁻ˢ)` the class
    average is within `D / K` of its `K`-clipped version for all registers in a ball. -/
theorem clip_error_box (P : FeedbackPLProgram S T L p) (hf : Limits.PseudoLipschitz f Lf pf) (cl : C) (R : ℝ)
    {Rc : ℝ} (hRc : 0 ≤ Rc) :
    ∃ D : ℝ, 0 ≤ D ∧ ∀ K : ℝ, 1 ≤ K → ∀ s : ℕ, ∃ K' : ℝ, 0 ≤ K' ∧ ∀ N : C → ℕ, Balanced N R (minDim N) →
      law S N {W | ∃ c : Fin r → ℝ, ‖c‖ ≤ Rc ∧
        D / K < |classAverage (S.setScalars c) T cl N f W - clipAvg S T cl f K c N W|} ≤
        ENNReal.ofReal (K' * (minDim N : ℝ) ^ (-(s : ℤ))) := by
  by_cases hR : 1 ≤ R
  swap
  · exact ⟨0, le_rfl, fun _ _ _ => ⟨0, le_rfl, fun N hN => absurd hN.R_one_le hR⟩⟩
  set J := Kstar R ((S.M : ℝ) + 1)
  have hJ : 0 ≤ J := Kstar_nonneg _ _
  set Rad := Rc + 2
  set Bc := ∑ j ∈ range T, (|S.σ j * S.φ j 0 0| + |S.ψ j 0 0|) + Rad
  obtain ⟨D, hD, hl1⟩ := classAverage_clip_l1 (J := S.M) (B := Bc) (R₀ := R) (L := L) (p := p) hf cl
  obtain ⟨Hs, hHs, hseed⟩ := clipAvg_seed_poly P hf cl R J Rad hJ (r := r)
  obtain ⟨Hc, hHc, hscal⟩ := clipAvg_scalars_poly P hf cl R J hJ (r := r)
  obtain ⟨Hn, hHn, hnear⟩ := avg_eq_clipAvg_of_near P R J hJ (r := r) (f := f)
  set E := pf + p * T + 1
  refine ⟨8 * D + 3, by positivity, fun K hK s => ?_⟩
  set q := 4 * E * (r + s + 2) with hq
  set k := 2 * (r + s + 1)
  obtain ⟨Hq, hHq, hBR⟩ := boundedReads_compl_case (C := C) (T := T) (J := S.M) (p := p) (L := L) (B := Bc)
    (R₀ := R) q
  have hK0 : 0 < K := by linarith
  have hE : 1 ≤ E := by omega
  set t := (8 * D + 1) / K
  set ε := 1 / K
  have hε : 0 < ε := by positivity
  have ht : 0 < t := by positivity
  -- Each register in the enlarged ball gives a member of the feedback family.
  have hl1' {N : C → ℕ} {ν : ℝ} (hB : Balanced N R ν) (c : Fin r → ℝ) (hc : ‖c‖ ≤ Rad) (U : ℝ) (hU : 1 ≤ U) :
      ∫⁻ V, ENNReal.ofReal |(∑ i : Fin (N cl), f (classRows (S.setScalars c) T cl N V i)) / N cl -
        clipAvg S T cl f U c N V| ∂law S N ≤ ENNReal.ofReal (D / U) :=
    hl1 ⟨S.setScalars c, N, ν, hB, le_rfl, P.setScalars c, setScalars_bias hc⟩ U hU
  have hBR' {N : C → ℕ} {ν : ℝ} (hB : Balanced N R ν) (c : Fin r → ℝ) (hc : ‖c‖ ≤ Rad) (U : ℝ) (hU : 0 < U) :
      law S N (boundedReads (S.setScalars c) T N U)ᶜ ≤ ENNReal.ofReal (R * ν * Hq / U ^ q) :=
    hBR ⟨S.setScalars c, N, ν, hB, le_rfl, P.setScalars c, setScalars_bias hc⟩ U hU
  -- Markov: the gap of two clipped averages exceeds `t` with probability at most `1/4`.
  have hmarkov {N : C → ℕ} {ν : ℝ} (hB : Balanced N R ν) (c : Fin r → ℝ) (hc : ‖c‖ ≤ Rad) {U : ℝ}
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
  -- The cutoff `σ_ν = ν^{1/(4E)}`, with `σ_ν^{4E} = ν`.
  let σ (m : ℕ) : ℝ := (m : ℝ) ^ (1 / ((4 * E : ℕ) : ℝ))
  have hs4 (m : ℕ) : σ m ^ (4 * E) = m := by
    rw [← Real.rpow_mul_natCast (Nat.cast_nonneg m), one_div_mul_cancel (by positivity), Real.rpow_one]
  have hstend : Tendsto σ atTop atTop :=
    (tendsto_rpow_atTop (by positivity)).comp tendsto_natCast_atTop_atTop
  -- The cutoffs are small against `√ν` and `ν` from some minimum width `ν₀` on.
  have hd2 : ∀ᶠ m : ℕ in atTop, Hn * σ m ^ (p * T) * (Real.sqrt m * (r / m)) ≤ 1 / 2 := by
    filter_upwards [hstend.eventually_ge_atTop (max 1 (2 * (Hn * r) + 1))] with m hsm
    have hx1 : 1 ≤ σ m := (le_max_left _ _).trans hsm
    have hb := (le_max_right _ _).trans hsm
    rw [← hs4 m]
    calc _ = Hn * r * σ m ^ (p * T) * (Real.sqrt (σ m ^ (4 * E)) / σ m ^ (4 * E)) := by ring
      _ ≤ Hn * r / σ m := scale_sqrt_le hx1 (by positivity) hE (by omega)
      _ ≤ 1 / 2 := by
          rw [div_le_iff₀ (by linarith)]
          nlinarith
  have hd3 : ∀ᶠ m : ℕ in atTop, Hc * σ m ^ (pf + p * T) * (r / m) + Hc * K ^ (pf + p * T) * (r / m) ≤ ε := by
    filter_upwards [hstend.eventually_ge_atTop (max K (2 * Hc * r * K + 1))] with m hsm
    have hKs : K ≤ σ m := (le_max_left _ _).trans hsm
    have hx1 : 1 ≤ σ m := hK.trans hKs
    have hb := (le_max_right _ _).trans hsm
    have hpow : K ^ (pf + p * T) ≤ σ m ^ (pf + p * T) := pow_le_pow_left₀ hK0.le hKs _
    rw [← hs4 m]
    calc _ ≤ 2 * Hc * r * σ m ^ (pf + p * T) / σ m ^ (4 * E) := by
          rw [mul_div_assoc', mul_div_assoc', ← add_div]
          gcongr
          nlinarith [mul_le_mul_of_nonneg_left hpow (show 0 ≤ Hc * r by positivity)]
      _ ≤ 2 * Hc * r / σ m := scale_le hx1 (by positivity) hE (by omega)
      _ ≤ ε := by
          rw [div_le_div_iff₀ (by linarith) hK0]
          nlinarith
  obtain ⟨ν₀, hν₀⟩ := eventually_atTop.1 ((hstend.eventually_ge_atTop K).and
    (hd2.and (hd3.and (eventually_ge_atTop 4))))
  set C₂ := (k + Real.sqrt 2) ^ (2 * k) * (K * (2 * Hs + 1)) ^ (2 * k)
  set y := R * Hq * 2 ^ q + C₂
  have hy0 : 0 ≤ y := by positivity
  refine ⟨(s : ℝ) ^ s + (2 * Rc + 3) ^ r * y + (ν₀ : ℝ) ^ s, by positivity, fun N hB => ?_⟩
  set ν := minDim N
  have hν1 : (1 : ℝ) ≤ ν := hB.one_le
  have hν0 : (0 : ℝ) < ν := by linarith
  have hνs : 0 ≤ (ν : ℝ) ^ (-(s : ℤ)) := zpow_nonneg hν0.le _
  have hνinv : (ν : ℝ) ^ (-(s : ℤ)) = 1 / (ν : ℝ) ^ s := by rw [zpow_neg, zpow_natCast, one_div]
  by_cases hsmall : ν < ν₀
  · -- Below `ν₀` the bound exceeds 1.
    refine prob_le_one.trans (ENNReal.one_le_ofReal.2 ?_)
    calc (1 : ℝ) = (ν : ℝ) ^ s * (ν : ℝ) ^ (-(s : ℤ)) := by
          rw [hνinv, mul_one_div_cancel (by positivity)]
      _ ≤ (ν₀ : ℝ) ^ s * (ν : ℝ) ^ (-(s : ℤ)) :=
          mul_le_mul_of_nonneg_right (pow_le_pow_left₀ hν0.le (by exact_mod_cast hsmall.le) s) hνs
      _ ≤ _ := mul_le_mul_of_nonneg_right (le_add_of_nonneg_left (by positivity)) hνs
  obtain ⟨hKs, hd2ν, hd3ν, hν4⟩ := hν₀ ν (not_lt.1 hsmall)
  have hs1 : 1 ≤ σ ν := hK.trans hKs
  have hs0 : 0 < σ ν := by linarith
  have hνn : 1 ≤ ν := by omega
  set op := operatorEvent S N J
  let X (c : Fin r → ℝ) (V : WIdx S N → ℝ) := clipAvg S T cl f (σ ν) c N V - clipAvg S T cl f K c N V
  let Bad : Set (WIdx S N → ℝ) := opᶜ ∪ ⋃ z : Fin r → Fin (2 * ⌈(ν : ℝ) * Rc⌉₊ + 1),
    ((boundedReads (S.setScalars (gridPt ν Rc z)) T N (σ ν / 2))ᶜ ∪
      (op ∩ {V | t + ε ≤ |X (gridPt ν Rc z) V|}))
  have hop4 : law S N opᶜ ≤ ENNReal.ofReal (1 / 4) := by
    refine (VardimRate.operatorEvent_compl_rate S hB 1).trans (ENNReal.ofReal_le_ofReal ?_)
    have h4 : (4 : ℝ) ≤ ν := by exact_mod_cast hν4
    rw [zpow_neg, zpow_natCast, pow_one, Nat.cast_one, pow_one, one_mul, one_div]
    exact inv_anti₀ (by norm_num) h4
  have hsq : Real.sqrt ν = σ ν ^ (2 * E) := by
    rw [← hs4 ν, show 4 * E = 2 * E * 2 by ring, pow_mul, Real.sqrt_sq (by positivity)]
  -- Each grid point's two bad events have mass `O(ν^{-(r+s+1)})`.
  have hpt (z : Fin r → Fin (2 * ⌈(ν : ℝ) * Rc⌉₊ + 1)) :
      law S N ((boundedReads (S.setScalars (gridPt ν Rc z)) T N (σ ν / 2))ᶜ ∪
        (op ∩ {V | t + ε ≤ |X (gridPt ν Rc z) V|})) ≤ ENNReal.ofReal (y / (ν : ℝ) ^ (r + s + 1)) := by
    have hcz := norm_gridPt_le hνn hRc z
    set cz := gridPt ν Rc z
    set Λ := (2 * Hs + 1) * σ ν ^ E / Real.sqrt ν with hΛdef
    have hΛ : 0 < Λ := by positivity
    have hlip : ∀ V ∈ op, ∀ V' ∈ op, |X cz V - X cz V'| ≤ Λ * Real.sqrt (∑ x, (V x - V' x) ^ 2) := by
      intro V hV V' hV'
      have h1 := hseed hB hs1 V hV V' hV' cz hcz
      have h2 := hseed hB hK V hV V' hV' cz hcz
      have hpow1 : σ ν ^ (pf + p * T) ≤ σ ν ^ E := pow_le_pow_right₀ hs1 (by omega)
      have hpow2 : K ^ (pf + p * T) ≤ σ ν ^ E := (pow_le_pow_left₀ hK0.le hKs _).trans hpow1
      have hd := Real.sqrt_nonneg (∑ x, (V x - V' x) ^ 2)
      have hX : X cz V - X cz V' = (clipAvg S T cl f (σ ν) cz N V - clipAvg S T cl f (σ ν) cz N V') -
          (clipAvg S T cl f K cz N V - clipAvg S T cl f K cz N V') := by
        simp only [X]
        ring
      rw [hX]
      calc _ ≤ |clipAvg S T cl f (σ ν) cz N V - clipAvg S T cl f (σ ν) cz N V'| +
            |clipAvg S T cl f K cz N V - clipAvg S T cl f K cz N V'| := abs_sub _ _
        _ ≤ Hs * σ ν ^ (pf + p * T) / Real.sqrt ν * Real.sqrt (∑ x, (V x - V' x) ^ 2) +
            Hs * K ^ (pf + p * T) / Real.sqrt ν * Real.sqrt (∑ x, (V x - V' x) ^ 2) := add_le_add h1 h2
        _ ≤ Hs * σ ν ^ E / Real.sqrt ν * Real.sqrt (∑ x, (V x - V' x) ^ 2) +
            Hs * σ ν ^ E / Real.sqrt ν * Real.sqrt (∑ x, (V x - V' x) ^ 2) := by gcongr
        _ = 2 * Hs * σ ν ^ E / Real.sqrt ν * Real.sqrt (∑ x, (V x - V' x) ^ 2) := by ring
        _ ≤ _ := by
            rw [hΛdef]
            gcongr
            linarith
    have hconc := concentration_of_typical (X := X cz) hε hΛ hop4 (hmarkov hB cz hcz hKs) hlip k
    have hbr := hBR' hB cz hcz (σ ν / 2) (by positivity)
    have e1 : R * ν * Hq / (σ ν / 2) ^ q = R * Hq * 2 ^ q / (ν : ℝ) ^ (r + s + 1) := by
      rw [← hs4 ν, div_pow, hq]
      field_simp
      ring
    have hratio : ε / Λ = σ ν ^ E / (K * (2 * Hs + 1)) := by
      simp only [ε, Λ]
      rw [hsq]
      field_simp
      ring
    have e2 : (k + Real.sqrt 2) ^ (2 * k) / (ε / Λ) ^ (2 * k) = C₂ / (ν : ℝ) ^ (r + s + 1) := by
      rw [hratio, div_pow, ← hs4 ν]
      simp only [C₂, k]
      field_simp
      ring
    refine (measure_union_le _ _).trans ((add_le_add hbr hconc).trans_eq ?_)
    rw [e1, e2, ← ENNReal.ofReal_add (by positivity) (by positivity), ← add_div]
  have hbad : law S N Bad ≤ ENNReal.ofReal ((s : ℝ) ^ s * (ν : ℝ) ^ (-(s : ℤ))) +
      ENNReal.ofReal ((2 * Rc + 3) ^ r * y * (ν : ℝ) ^ (-(s : ℤ))) := by
    refine (measure_union_le _ _).trans (add_le_add (VardimRate.operatorEvent_compl_rate S hB s)
      ((measure_iUnion_fintype_le _ _).trans ((sum_le_sum fun z _ => hpt z).trans ?_)))
    rw [sum_const, card_univ, nsmul_eq_mul, Fintype.card_fun, Fintype.card_fin, Fintype.card_fin,
      ← ENNReal.ofReal_natCast, ← ENNReal.ofReal_mul (Nat.cast_nonneg _)]
    refine ENNReal.ofReal_le_ofReal ?_
    have hg := grid_card_le hνn hRc (r := r) (div_nonneg hy0 (pow_nonneg hν0.le s))
    calc _ = (((2 * ⌈(ν : ℝ) * Rc⌉₊ + 1 : ℕ) : ℝ)) ^ r * (y / (ν : ℝ) ^ s / (ν : ℝ) ^ (r + 1)) := by
          push_cast
          rw [div_div, ← pow_add, show s + (r + 1) = r + s + 1 by ring]
      _ ≤ (2 * Rc + 3) ^ r * (y / (ν : ℝ) ^ s) / ν := hg
      _ ≤ (2 * Rc + 3) ^ r * (y / (ν : ℝ) ^ s) := div_le_self (by positivity) hν1
      _ = _ := by rw [hνinv, mul_one_div, mul_div_assoc]
  refine (measure_mono fun W hW => ?_).trans (hbad.trans ?_)
  swap
  · rw [← ENNReal.ofReal_add (by positivity) (by positivity), ← add_mul]
    exact ENNReal.ofReal_le_ofReal (mul_le_mul_of_nonneg_right (le_add_of_nonneg_right (by positivity)) hνs)
  -- Off `Bad`, the clipping error is uniformly small (the original argument at the width `ν`).
  obtain ⟨c, hc, hlt⟩ := hW
  by_contra hm
  refine (not_lt.2 ?_) hlt
  obtain ⟨z, hz⟩ := exists_gridPt hνn hc
  have hcz := norm_gridPt_le hνn hRc z
  set cz := gridPt ν Rc z
  have hWop : W ∈ op := by
    by_contra h
    exact hm (Or.inl h)
  have hWz : W ∉ (boundedReads (S.setScalars cz) T N (σ ν / 2))ᶜ ∪ (op ∩ {V | t + ε ≤ |X cz V|}) :=
    fun h => hm (Or.inr (Set.mem_iUnion.2 ⟨z, h⟩))
  have hBRz : W ∈ boundedReads (S.setScalars cz) T N (σ ν / 2) := by
    by_contra h
    exact hWz (Or.inl h)
  have hXz : |clipAvg S T cl f (σ ν) cz N W - clipAvg S T cl f K cz N W| < t + ε := by
    by_contra h
    exact hWz (Or.inr ⟨hWop, not_lt.1 h⟩)
  have hsc : ∑ b, |c b - cz b| ≤ r / ν := by
    have hb (b : Fin r) : |c b - cz b| ≤ 1 / ν := by
      simpa only [Pi.sub_apply, Real.norm_eq_abs] using (norm_le_pi_norm (c - cz) b).trans hz
    calc _ ≤ ∑ _b : Fin r, 1 / (ν : ℝ) := sum_le_sum fun b _ => hb b
      _ = r / ν := by
          rw [sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul]
          ring
  have hcond : Hn * σ ν ^ (p * T) * (Real.sqrt ν * ∑ b, |c b - cz b|) ≤ σ ν / 2 :=
    (mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left hsc (Real.sqrt_nonneg _)) (by positivity)).trans
      (hd2ν.trans (by linarith))
  change |(∑ i : Fin (N cl), f (classRows (S.setScalars c) T cl N W i)) / N cl - _| ≤ _
  rw [hnear hB hs1 W hWop c cz hBRz hcond cl]
  have h1 := hscal hB hs1 W hWop c cz
  have h2 := hscal hB hK W hWop c cz
  have h12 := (add_le_add (h1.trans (mul_le_mul_of_nonneg_left hsc (by positivity)))
    (h2.trans (mul_le_mul_of_nonneg_left hsc (by positivity)))).trans hd3ν
  have key := abs_add_three (clipAvg S T cl f (σ ν) cz N W - clipAvg S T cl f K cz N W)
    (clipAvg S T cl f (σ ν) c N W - clipAvg S T cl f (σ ν) cz N W)
    (clipAvg S T cl f K cz N W - clipAvg S T cl f K c N W)
  rw [abs_sub_comm (clipAvg S T cl f K cz N W)] at key
  calc _ = |(clipAvg S T cl f (σ ν) cz N W - clipAvg S T cl f K cz N W) +
        (clipAvg S T cl f (σ ν) c N W - clipAvg S T cl f (σ ν) cz N W) +
        (clipAvg S T cl f K cz N W - clipAvg S T cl f K c N W)| := congrArg abs (by ring)
    _ ≤ t + ε + ε := by linarith
    _ = (8 * D + 3) / K := by ring

/-- **Registers near `c₀` on a balanced box**: at every order `s` there is `δ > 0` such that, outside an event of mass
    `O((min N)⁻ˢ)`, every register within `δ` of `c₀` gives a class average within `ε` of the limit frozen at `c₀` at
    the profile's own ratios. -/
theorem scalars_balanced_rate (P : FeedbackPLProgram S T L p) (hf : Limits.PseudoLipschitz f Lf pf) (cl : C)
    (c₀ : Fin r → ℝ) {R ε : ℝ} (hε : 0 < ε) (s : ℕ) :
    ∃ δ : ℝ, 0 < δ ∧ ∃ K : ℝ, 0 ≤ K ∧ ∀ N : C → ℕ, Balanced N R (minDim N) →
      law S N {W | ∃ c : Fin r → ℝ, ‖c - c₀‖ ≤ δ ∧ ε ≤ |classAverage (S.setScalars c) T cl N f W -
        (S.setScalars c₀).classRowLimit T (minimumRatios N) cl f|} ≤
        ENNReal.ofReal (K * (minDim N : ℝ) ^ (-(s : ℤ))) := by
  by_cases hR : 1 ≤ R
  swap
  · exact ⟨1, one_pos, 0, le_rfl, fun N hN => absurd hN.R_one_le hR⟩
  set J := Kstar R ((S.M : ℝ) + 1)
  obtain ⟨D, hD, hclip⟩ := clip_error_box P hf cl R (Rc := ‖c₀‖ + 1) (by positivity) (r := r)
  set U := max 1 (8 * D / ε)
  have hU : 1 ≤ U := le_max_left _ _
  have hU0 : 0 < U := by linarith
  have hDU : D / U ≤ ε / 8 := by
    rw [div_le_iff₀ hU0]
    have := (div_le_iff₀ hε).1 (le_max_right 1 (8 * D / ε))
    linarith
  obtain ⟨K₁, hK₁, h₁⟩ := hclip U hU s
  obtain ⟨Hc, hHc, hscal⟩ := clipAvg_scalars_poly P hf cl R J (Kstar_nonneg _ _) (r := r)
  obtain ⟨K₂, hK₂, h₂⟩ := vardim_feedback_balanced_rate (S.setScalars c₀) (P.setScalars c₀) hf cl (R := R)
    (ε := ε / 4) (by positivity) s
  set M := Hc * U ^ (pf + p * T) * r + 1
  have hM : 0 < M := by positivity
  set δ := min 1 (ε / (4 * M))
  refine ⟨δ, lt_min one_pos (by positivity), K₁ + s ^ s + K₂, by positivity, fun N hB => ?_⟩
  set ℓ := (S.setScalars c₀).classRowLimit T (minimumRatios N) cl f
  let A (c : Fin r → ℝ) (W : WIdx S N → ℝ) := classAverage (S.setScalars c) T cl N f W
  have hsub : {W | ∃ c : Fin r → ℝ, ‖c - c₀‖ ≤ δ ∧ ε ≤ |A c W - ℓ|} ⊆
      {W | ∃ c : Fin r → ℝ, ‖c‖ ≤ ‖c₀‖ + 1 ∧ D / U < |A c W - clipAvg S T cl f U c N W|} ∪
        (operatorEvent S N J)ᶜ ∪ {W | ε / 4 ≤ |A c₀ W - ℓ|} := by
    rintro W ⟨c, hc, hdev⟩
    by_contra hW
    simp only [Set.mem_union, Set.mem_ofPred_eq, Set.mem_compl_iff, not_or, not_exists, not_and, not_lt,
      not_le, not_not] at hW
    obtain ⟨⟨hclipW, hop⟩, h0⟩ := hW
    have hcn : ‖c‖ ≤ ‖c₀‖ + 1 := by
      have := norm_le_norm_add_norm_sub' c c₀
      linarith [min_le_left 1 (ε / (4 * M))]
    have hsum : ∑ b, |c b - c₀ b| ≤ r * δ := by
      have hb (b : Fin r) : |c b - c₀ b| ≤ δ := by
        simpa only [Pi.sub_apply, Real.norm_eq_abs] using (norm_le_pi_norm (c - c₀) b).trans hc
      calc _ ≤ ∑ _b : Fin r, δ := sum_le_sum fun b _ => hb b
        _ = r * δ := by rw [sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul]
    have h2 : |clipAvg S T cl f U c N W - clipAvg S T cl f U c₀ N W| ≤ ε / 4 := by
      calc _ ≤ Hc * U ^ (pf + p * T) * ∑ b, |c b - c₀ b| := hscal hB hU W hop c c₀
        _ ≤ Hc * U ^ (pf + p * T) * (r * δ) := mul_le_mul_of_nonneg_left hsum (by positivity)
        _ ≤ M * δ := by nlinarith [lt_min one_pos (show 0 < ε / (4 * M) by positivity)]
        _ ≤ M * (ε / (4 * M)) := mul_le_mul_of_nonneg_left (min_le_right _ _) hM.le
        _ = ε / 4 := by field_simp
    have h1 := hclipW c hcn
    have h3 := hclipW c₀ (by linarith [norm_nonneg c₀])
    have key := abs_sub_le (A c W) (clipAvg S T cl f U c N W) ℓ
    have key2 := abs_sub_le (clipAvg S T cl f U c N W) (clipAvg S T cl f U c₀ N W) ℓ
    have key3 := abs_sub_le (clipAvg S T cl f U c₀ N W) (A c₀ W) ℓ
    rw [abs_sub_comm (clipAvg S T cl f U c₀ N W) (A c₀ W)] at key3
    linarith
  refine (measure_mono hsub).trans ((measure_union_le _ _).trans ((add_le_add ((measure_union_le _ _).trans
    (add_le_add (h₁ N hB) (VardimRate.operatorEvent_compl_rate S hB s))) (h₂ N hB)).trans_eq ?_))
  rw [← ENNReal.ofReal_add (by positivity) (by positivity), ← ENNReal.ofReal_add (by positivity) (by positivity),
    ← add_mul, ← add_mul]

omit [DecidableEq C] [Fintype C] [Nonempty C] in
/-- Borel–Cantelli on register-uniform bad events: summable tails at every tolerance and registers `θ_m → c₀` a.s.,
    with no measurability, give `X_m(θ_m, W_m) - ℓ_m → 0` a.s. -/
theorem ae_tendsto_of_register_tails {Ω : ℕ → Type*} [∀ m, MeasurableSpace (Ω m)] {μ : ∀ m, Measure (Ω m)}
    {X : ∀ m, (Fin r → ℝ) → Ω m → ℝ} {ℓ : ℕ → ℝ} {c₀ : Fin r → ℝ}
    (h : ∀ ε > (0 : ℝ), ∃ δ > (0 : ℝ), ∑' m, μ m {W | ∃ c, ‖c - c₀‖ ≤ δ ∧ ε ≤ |X m c W - ℓ m|} ≠ ∞)
    {Ω' : Type*} [MeasurableSpace Ω'] (Pr : Measure Ω') (W : ∀ m, Ω' → Ω m) (hW : ∀ m, Measurable (W m))
    (hlaw : ∀ m, Pr.map (W m) = μ m) (θ : ℕ → Ω' → Fin r → ℝ)
    (hθ : ∀ᵐ ω ∂Pr, Tendsto (fun m => θ m ω) atTop (𝓝 c₀)) :
    ∀ᵐ ω ∂Pr, Tendsto (fun m => X m (θ m ω) (W m ω) - ℓ m) atTop (𝓝 0) := by
  choose δ hδ hsum using fun j : ℕ => h (1 / ((j : ℝ) + 1)) (by positivity)
  have hae (j : ℕ) := ProgramsAS.ae_eventually_of_summable (hsum j) Pr W hW hlaw
  filter_upwards [hθ, ae_all_iff.2 hae] with ω hθω hω
  refine Metric.tendsto_nhds.2 fun η hη => ?_
  obtain ⟨j, hj⟩ := exists_nat_one_div_lt hη
  filter_upwards [hω j, Metric.tendsto_nhds.1 hθω (δ j) (hδ j)] with m hm hθm
  rw [Real.dist_eq, sub_zero]
  by_contra hge
  exact hm ⟨θ m ω, (dist_eq_norm (θ m ω) c₀ ▸ hθm).le, hj.le.trans (not_lt.1 hge)⟩

omit [DecidableEq C] [Fintype C] [Nonempty C] in
/-- In probability: register-uniform tails tending to 0 and `θ_m → c₀` in outer probability give outer
    probabilities of an `ε`-deviation of `X_m(θ_m, W_m) - ℓ_m` tending to 0. -/
theorem tendsto_measure_of_register_tails {Ω : ℕ → Type*} [∀ m, MeasurableSpace (Ω m)] {μ : ∀ m, Measure (Ω m)}
    {X : ∀ m, (Fin r → ℝ) → Ω m → ℝ} {ℓ : ℕ → ℝ} {c₀ : Fin r → ℝ}
    (h : ∀ ε > (0 : ℝ), ∃ δ > (0 : ℝ),
      Tendsto (fun m => μ m {W | ∃ c, ‖c - c₀‖ ≤ δ ∧ ε ≤ |X m c W - ℓ m|}) atTop (𝓝 0))
    {Ω' : Type*} [MeasurableSpace Ω'] (Pr : Measure Ω') (W : ∀ m, Ω' → Ω m) (hW : ∀ m, Measurable (W m))
    (hlaw : ∀ m, Pr.map (W m) = μ m) (θ : ℕ → Ω' → Fin r → ℝ)
    (hθ : ∀ δ > (0 : ℝ), Tendsto (fun m => Pr {ω | δ < ‖θ m ω - c₀‖}) atTop (𝓝 0)) {ε : ℝ} (hε : 0 < ε) :
    Tendsto (fun m => Pr {ω | ε ≤ |X m (θ m ω) (W m ω) - ℓ m|}) atTop (𝓝 0) := by
  obtain ⟨δ, hδ, hbad⟩ := h ε hε
  refine tendsto_of_tendsto_of_tendsto_of_le_of_le tendsto_const_nhds (by simpa using (hθ δ hδ).add hbad)
    (fun _ => zero_le) fun m => (measure_mono fun ω hω => ?_).trans ((measure_union_le _ _).trans
      (add_le_add le_rfl ((Measure.le_map_apply (hW m).aemeasurable _).trans_eq (by rw [hlaw m]))))
  rcases le_or_gt ‖θ m ω - c₀‖ δ with hθm | hθm
  · exact Or.inr ⟨θ m ω, hθm, hω⟩
  · exact Or.inl hθm

end TensorEngine.VardimReal
